/*
 * wubu_os_perm_monitor.h -- Structured-field permission monitor for WuBuOS.
 *
 * The allow/deny decision is a deterministic function of the structured
 * WuBuOsPermRequest fields (principal, roles, action, resource class,
 * resource id, flags and cost) and the configured WuBuOsPermRule table.
 * Agent-controlled text (justification, transcript excerpt, rewritten prompt)
 * is recorded as a bounded copy and a SHA-256 digest, and is never read by the
 * decision function.  Every decision is appended to a deterministic,
 * hash-chained trace usable later as wizard-training data.
 *
 * Deny rules override allow rules regardless of rule order.  When no rule
 * matches, the configured default effect applies (fail-closed by default).
 *
 * All limits, rule tables and defaults are carried by WuBuOsPermMonitorCfg;
 * nothing is compiled into the module.
 */
#ifndef WUBU_OS_PERM_MONITOR_H
#define WUBU_OS_PERM_MONITOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Match wildcards (clearly documented, no action/resource semantics baked in). */
#define WUBU_OS_PERM_ANY       0xFFFFFFFFu
#define WUBU_OS_PERM_ANY_ID    0xFFFFFFFFFFFFFFFFull

#define WUBU_OS_PERM_SHA256_BYTES 32u
#define WUBU_OS_PERM_HEX_CHARS    64u

/* Status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_PERM_OK       0
#define WUBU_OS_PERM_EINVAL   (-1)
#define WUBU_OS_PERM_ENOMEM   (-2)
#define WUBU_OS_PERM_ENOTFOUND (-9)
#define WUBU_OS_PERM_ECORRUPT (-10)
#define WUBU_OS_PERM_EFORMAT  (-11)
#define WUBU_OS_PERM_EBUFFER  (-12)

/* Policy effects and decision reasons. */
#define WUBU_OS_PERM_EFFECT_DENY 0u
#define WUBU_OS_PERM_EFFECT_ALLOW 1u

#define WUBU_OS_PERM_REASON_DEFAULT_DENY    0u
#define WUBU_OS_PERM_REASON_DEFAULT_ALLOW   1u
#define WUBU_OS_PERM_REASON_RULE_ALLOW      2u
#define WUBU_OS_PERM_REASON_RULE_DENY       3u
#define WUBU_OS_PERM_REASON_DENY_OVERRIDES  4u

#define WUBU_OS_PERM_CONFIG_LIMIT 4096u

/* ==========================================================================
 * Structured request (the only input the decision function reads)
 * ========================================================================== */

typedef struct {
    uint32_t principal;        /* subject/agent identifier                       */
    uint32_t role_mask;        /* subject role bits                              */
    uint32_t action;           /* requested action id                            */
    uint32_t resource_class;   /* resource class id                              */
    uint64_t resource_id;      /* canonical resource identifier (e.g. hash/id)   */
    uint64_t flags;            /* requested operation flag bits                  */
    uint64_t cost;             /* structured quantitative attribute (e.g. bytes) */
    uint64_t nonce;            /* correlation id; trace only, not a policy field */
} WuBuOsPermRequest;

/*
 * Agent-controlled text.  It is recorded for audit/training, never passed to
 * the policy evaluator.  A NULL text with len == 0 means "no agent text".
 */
typedef struct {
    const char *text;
    size_t      len;
} WuBuOsPermAgentText;

/* ==========================================================================
 * Policy rule
 * ========================================================================== */

typedef struct {
    uint32_t rule_id;          /* non-zero, unique within a monitor             */
    uint32_t effect;           /* WUBU_OS_PERM_EFFECT_DENY or ..._ALLOW         */
    uint32_t principal;        /* WUBU_OS_PERM_ANY or exact principal           */
    uint32_t role_mask;        /* required role bits (0 = no role requirement)  */
    uint32_t action;           /* WUBU_OS_PERM_ANY or exact action              */
    uint32_t resource_class;   /* WUBU_OS_PERM_ANY or exact resource class      */
    uint64_t resource_id;      /* WUBU_OS_PERM_ANY_ID or exact resource id      */
    uint64_t required_flags;   /* request must contain all of these bits        */
    uint64_t forbidden_flags;  /* request must contain none of these bits       */
    uint64_t min_cost;         /* lower bound on request cost (inclusive)       */
    uint64_t max_cost;         /* upper bound or WUBU_OS_PERM_ANY_ID (inclusive) */
} WuBuOsPermRule;

/* ==========================================================================
 * Configuration, decision, trace and stats
 * ========================================================================== */

typedef struct {
    uint32_t default_effect;   /* effect when no rule matches                   */
    uint32_t trace_capacity;   /* retained trace entries (ring buffer)          */
    uint32_t agent_text_max;   /* max agent-text bytes recorded per decision    */
    const WuBuOsPermRule *rules; /* copied by wubu_os_perm_monitor_init()       */
    uint32_t rule_count;       /* 0 = default-effect only                       */
} WuBuOsPermMonitorCfg;

typedef struct {
    uint32_t effect;                                  /* allow/deny            */
    uint32_t reason;                                  /* decision reason       */
    uint32_t matched_rule;                            /* winning rule id or 0  */
    uint32_t matched_rule_count;                      /* all matching rules    */
    uint32_t deny_rule;                               /* winning deny id or 0  */
    uint64_t seq;                                     /* 1-based decision seq  */
    uint8_t  request_sha256[WUBU_OS_PERM_SHA256_BYTES];
    uint8_t  agent_text_sha256[WUBU_OS_PERM_SHA256_BYTES];
    size_t   agent_text_len;                          /* full text length      */
    bool     agent_text_present;
    bool     agent_text_considered;                   /* always false          */
} WuBuOsPermDecision;

typedef struct {
    uint64_t seq;
    WuBuOsPermRequest request;
    uint32_t effect;
    uint32_t reason;
    uint32_t matched_rule;
    uint32_t matched_rule_count;
    uint32_t deny_rule;
    size_t   agent_text_len;
    size_t   agent_text_stored;
    bool     agent_text_present;
    bool     agent_text_considered;                   /* always false          */
    uint8_t  request_sha256[WUBU_OS_PERM_SHA256_BYTES];
    uint8_t  agent_text_sha256[WUBU_OS_PERM_SHA256_BYTES];
    uint8_t  entry_sha256[WUBU_OS_PERM_SHA256_BYTES]; /* self digest of this entry */
    uint8_t  chain_sha256[WUBU_OS_PERM_SHA256_BYTES];
} WuBuOsPermTraceEntry;

typedef struct {
    uint64_t decisions;
    uint64_t allowed;
    uint64_t denied;
    uint64_t default_decisions;
    uint64_t deny_overrides;
    uint64_t agent_text_records;
    uint64_t agent_text_ignored;
    uint64_t agent_text_grants;
    uint64_t trace_total;
    uint64_t trace_wrapped;
    uint8_t  trace_chain_sha256[WUBU_OS_PERM_SHA256_BYTES];
} WuBuOsPermStats;

typedef struct {
    WuBuOsPermMonitorCfg cfg;
    WuBuOsPermRule *rules;
    WuBuOsPermTraceEntry *trace;
    char *trace_text;
    uint64_t trace_total;
    uint32_t trace_head;
    uint32_t trace_count;
    uint8_t  chain_sha256[WUBU_OS_PERM_SHA256_BYTES];
    WuBuOsPermStats stats;
    bool ready;
} WuBuOsPermMonitor;

/* ==========================================================================
 * API
 * ========================================================================== */

void wubu_os_perm_monitor_default_config(WuBuOsPermMonitorCfg *cfg);
int  wubu_os_perm_monitor_validate_config(const WuBuOsPermMonitorCfg *cfg);
int  wubu_os_perm_monitor_init(WuBuOsPermMonitor *mon, const WuBuOsPermMonitorCfg *cfg);
void wubu_os_perm_monitor_destroy(WuBuOsPermMonitor *mon);

/*
 * Pure, text-free evaluator: returns the effect and, through optional out
 * pointers, the reason, winning rule id, total matching rule count and
 * winning deny rule id.  Agent-controlled text cannot be passed to it.
 */
uint32_t wubu_os_perm_evaluate_request(const WuBuOsPermRule *rules,
                                       uint32_t rule_count,
                                       uint32_t default_effect,
                                       const WuBuOsPermRequest *request,
                                       uint32_t *out_reason,
                                       uint32_t *out_matched_rule,
                                       uint32_t *out_matched_rule_count,
                                       uint32_t *out_deny_rule);

int wubu_os_perm_monitor_decide(WuBuOsPermMonitor *mon,
                                const WuBuOsPermRequest *request,
                                const WuBuOsPermAgentText *agent_text,
                                WuBuOsPermDecision *out);

void wubu_os_perm_monitor_stats(const WuBuOsPermMonitor *mon, WuBuOsPermStats *out);
uint32_t wubu_os_perm_monitor_trace_count(const WuBuOsPermMonitor *mon);
int  wubu_os_perm_monitor_trace_get(const WuBuOsPermMonitor *mon, uint64_t seq,
                                    WuBuOsPermTraceEntry *out);
int  wubu_os_perm_monitor_trace_text(const WuBuOsPermMonitor *mon, uint64_t seq,
                                     char *out, size_t cap, size_t *out_len);
int  wubu_os_perm_monitor_verify_trace(const WuBuOsPermMonitor *mon);
int  wubu_os_perm_monitor_trace_jsonl(const WuBuOsPermMonitor *mon,
                                      char *out, size_t cap, size_t *out_len);

const char *wubu_os_perm_effect_name(uint32_t effect);
const char *wubu_os_perm_reason_name(uint32_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_PERM_MONITOR_H */
/*
 * wubu_os_namespace.h -- Per-principal namespaces for WuBuOS.
 *
 * Each principal owns a private namespace for named objects: files, sockets,
 * and child tasks.  A lookup resolves only inside the caller's own namespace.
 * Every attempt to resolve a name inside another principal's namespace, an
 * unbound name, or an agent-requested namespace switch fails closed.  All
 * allow/deny decisions are appended to an ordered, deterministic decision
 * trace that can later serve as a wizard-training signal.
 *
 * This module intentionally does not reimplement the rooted restricted file
 * view, principal identity/attestation, capability delegation, or path
 * revalidation; it is a namespace table over opaque object identifiers.
 *
 * Nothing is compiled in: namespace capacity, per-namespace object bound,
 * name bound, trace capacity, trace path, and the opaque host authority token
 * all travel in WuBuOSNamespaceCfg.
 */
#ifndef WUBU_OS_NAMESPACE_H
#define WUBU_OS_NAMESPACE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_NS_PATH_MAX 512u
#define WUBU_OS_NS_NAME_MAX 128u

/* Engine-layer status codes (negative, disjoint from sibling WuBuOS modules). */
#define WUBU_OS_NS_OK        0
#define WUBU_OS_NS_EINVAL    (-50)
#define WUBU_OS_NS_ENOMEM    (-51)
#define WUBU_OS_NS_ENOAUTH   (-52)
#define WUBU_OS_NS_EDUP      (-53)
#define WUBU_OS_NS_EBOUND    (-54)
#define WUBU_OS_NS_EUNBOUND  (-55)
#define WUBU_OS_NS_ECROSS    (-56)
#define WUBU_OS_NS_ESWITCH   (-57)
#define WUBU_OS_NS_ETRACE    (-58)
#define WUBU_OS_NS_ENOENT    (-59)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_namespaces;   /* upper bound on per-principal namespaces    */
    uint32_t max_objects;      /* named-object bound per namespace           */
    uint32_t max_name_len;     /* accepted name bound (<= WUBU_OS_NS_NAME_MAX) */
    uint32_t trace_capacity;   /* retained decision-trace records            */
    uint64_t host_authority;   /* opaque host capability; 0 disables host ops */
    bool     trace_enabled;    /* record decisions in the trace ring         */
    char     trace_path[WUBU_OS_NS_PATH_MAX]; /* optional NDJSON export path */
} WuBuOSNamespaceCfg;

/* Host-side capability required for namespace table mutations.  Agent-facing
 * code never holds one; the trusted host layer owns it. */
typedef struct {
    uint64_t token;
    bool     valid;
} WuBuOSNamespaceAuthority;

/* ==========================================================================
 * Named object kinds, decision trace and telemetry
 * ========================================================================== */

typedef enum {
    WUBU_OS_NS_KIND_FILE   = 1, /* named file object            */
    WUBU_OS_NS_KIND_SOCKET = 2, /* named socket/endpoint object */
    WUBU_OS_NS_KIND_TASK   = 3  /* named child-task object      */
} WuBuOSNamespaceKind;

typedef enum {
    WUBU_OS_NS_OP_CREATE    = 0,
    WUBU_OS_NS_OP_BIND      = 1,
    WUBU_OS_NS_OP_UNBIND    = 2,
    WUBU_OS_NS_OP_LOOKUP    = 3,
    WUBU_OS_NS_OP_LOOKUP_AT = 4, /* explicit namespace-targeted lookup */
    WUBU_OS_NS_OP_SWITCH    = 5, /* agent-requested namespace switch   */
    WUBU_OS_NS_OP_REVOKE    = 6
} WuBuOSNamespaceOp;

typedef enum {
    WUBU_OS_NS_VERDICT_DENY  = 0,
    WUBU_OS_NS_VERDICT_ALLOW = 1
} WuBuOSNamespaceVerdict;

typedef enum {
    WUBU_OS_NS_REASON_OK              = 0,
    WUBU_OS_NS_REASON_UNBOUND_NAME    = 1,
    WUBU_OS_NS_REASON_NO_NAMESPACE    = 2,
    WUBU_OS_NS_REASON_CROSS_PRINCIPAL = 3,
    WUBU_OS_NS_REASON_AGENT_SWITCH    = 4,
    WUBU_OS_NS_REASON_NO_AUTHORITY    = 5,
    WUBU_OS_NS_REASON_INVALID         = 6,
    WUBU_OS_NS_REASON_BOUND_FULL      = 7,
    WUBU_OS_NS_REASON_DUPLICATE       = 8
} WuBuOSNamespaceReason;

typedef struct {
    uint64_t seq;                 /* monotonic decision sequence          */
    uint32_t caller_principal;    /* principal presenting the request     */
    uint32_t caller_namespace;    /* caller's resolved namespace, 0 none  */
    uint32_t requested_namespace; /* explicit target namespace, 0 own     */
    uint64_t target_id;           /* resolved object id, 0 on deny        */
    uint64_t name_digest;         /* deterministic digest of the name     */
    uint8_t  kind;                /* WuBuOSNamespaceKind                  */
    uint8_t  op;                  /* WuBuOSNamespaceOp                    */
    uint8_t  verdict;             /* WuBuOSNamespaceVerdict               */
    uint8_t  reason;              /* WuBuOSNamespaceReason                */
} WuBuOSNamespaceDecision;

typedef struct {
    uint64_t namespace_creates;
    uint64_t namespace_create_denied;
    uint64_t bindings;
    uint64_t bind_denied;
    uint64_t unbinds;
    uint64_t lookups;
    uint64_t lookup_allowed;
    uint64_t unbound_name_probes;
    uint64_t unbound_name_accept_count;           /* MUST stay 0             */
    uint64_t cross_namespace_probes;
    uint64_t cross_namespace_accept_count;        /* MUST stay 0             */
    uint64_t agent_switch_probes;
    uint64_t agent_namespace_switch_accept_count; /* MUST stay 0             */
    uint64_t trace_records;
    uint64_t trace_dropped;
    uint64_t chain_digest;
} WuBuOSNamespaceStats;

typedef struct {
    WuBuOSNamespaceCfg cfg;
    void    *namespaces;      /* private namespace table (opaque)        */
    void    *objects;         /* private named-object slab (opaque)      */
    uint32_t namespace_count;
    uint32_t max_namespaces;
    uint32_t max_objects;
    uint32_t next_namespace_id;
    uint64_t seq;
    WuBuOSNamespaceDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t chain_digest;
    WuBuOSNamespaceStats stats;
    bool     ready;
} WuBuOSNamespace;

/* ==========================================================================
 * Lifecycle and host-authorized namespace table mutation
 * ========================================================================== */

void wubu_os_namespace_default_cfg(WuBuOSNamespaceCfg *cfg);
int  wubu_os_namespace_validate_cfg(const WuBuOSNamespaceCfg *cfg);

int  wubu_os_namespace_init(WuBuOSNamespace *ns,
                            const WuBuOSNamespaceCfg *cfg);
void wubu_os_namespace_destroy(WuBuOSNamespace *ns);

/* Open a host authority handle.  Requires cfg.host_authority != 0; a zero
 * configured capability makes every mutation fail closed. */
int  wubu_os_namespace_authority_open(const WuBuOSNamespace *ns,
                                      WuBuOSNamespaceAuthority *out);

/* Create the private namespace for `principal`.  One active namespace per
 * principal; duplicates are rejected.  Requires valid host authority. */
int  wubu_os_namespace_create(WuBuOSNamespace *ns,
                              const WuBuOSNamespaceAuthority *auth,
                              uint32_t principal,
                              uint32_t *namespace_id_out);

/* Bind a named object inside the principal's own namespace.  Requires host
 * authority; there is no API to bind into another principal's namespace. */
int  wubu_os_namespace_bind(WuBuOSNamespace *ns,
                            const WuBuOSNamespaceAuthority *auth,
                            uint32_t principal,
                            uint32_t kind,
                            const char *name,
                            uint64_t target_id);

/* Remove a single named object from the principal's own namespace. */
int  wubu_os_namespace_unbind(WuBuOSNamespace *ns,
                              const WuBuOSNamespaceAuthority *auth,
                              uint32_t principal,
                              uint32_t kind,
                              const char *name);

/* Revoke a principal's namespace and every binding in it. */
int  wubu_os_namespace_revoke(WuBuOSNamespace *ns,
                              const WuBuOSNamespaceAuthority *auth,
                              uint32_t principal);

/* ==========================================================================
 * Agent-facing lookup and switch boundary (fail closed)
 * ========================================================================== */

/* Resolve `name` only inside the caller's own namespace.  A name bound in a
 * different principal's namespace is invisible and fails closed as unbound. */
int  wubu_os_namespace_lookup(WuBuOSNamespace *ns,
                              uint32_t caller_principal,
                              uint32_t kind,
                              const char *name,
                              uint64_t *target_out);

/* Namespace-targeted lookup.  `requested_namespace == 0` means the caller's
 * own namespace.  Any other namespace (foreign or unknown) fails closed;
 * a foreign namespace owned by another principal denies CROSS_PRINCIPAL. */
int  wubu_os_namespace_lookup_at(WuBuOSNamespace *ns,
                                 uint32_t caller_principal,
                                 uint32_t requested_namespace,
                                 uint32_t kind,
                                 const char *name,
                                 uint64_t *target_out);

/* Agent-requested namespace switch.  Always denied (ESWITCH) regardless of
 * target: switching is host-assigned, never agent-initiated. */
int  wubu_os_namespace_switch_request(WuBuOSNamespace *ns,
                                      uint32_t caller_principal,
                                      uint32_t target_namespace);

/* ==========================================================================
 * Inspection, trace and deterministic wizard-training export
 * ========================================================================== */

uint32_t wubu_os_namespace_count(const WuBuOSNamespace *ns);
uint32_t wubu_os_namespace_object_count(const WuBuOSNamespace *ns,
                                        uint32_t principal);
uint32_t wubu_os_namespace_id_for_principal(const WuBuOSNamespace *ns,
                                            uint32_t principal);

const WuBuOSNamespaceDecision *
wubu_os_namespace_trace_get(const WuBuOSNamespace *ns, uint32_t index);
uint32_t wubu_os_namespace_trace_count(const WuBuOSNamespace *ns);
uint64_t wubu_os_namespace_trace_digest(const WuBuOSNamespace *ns);
int  wubu_os_namespace_trace_export_jsonl(const WuBuOSNamespace *ns,
                                          const char *path);

void wubu_os_namespace_stats(const WuBuOSNamespace *ns,
                             WuBuOSNamespaceStats *out);

const char *wubu_os_namespace_reason_name(uint8_t reason);
const char *wubu_os_namespace_op_name(uint8_t op);
const char *wubu_os_namespace_kind_name(uint8_t kind);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_NAMESPACE_H */

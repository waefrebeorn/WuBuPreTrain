/*
 * wubu_os_principal.h -- Agent principal identity and effect attribution for
 *                        WuBuOS.
 *
 * Gives the agent a principal of its own, distinct from the human operator or
 * a shared service account.  Every side-effecting operation is attributed to a
 * caller-supplied principal presented as an attested effect claim.  The engine
 * binds one active principal per execution context and fails closed:
 *
 *   - a claim with no principal (or no active binding) is denied MISSING;
 *   - a claim for a valid principal that is not the bound caller is denied
 *     MISMATCH;
 *   - a claim for an unknown identity, or one whose attestation tag does not
 *     verify against the registered identity and effect, is denied FORGED.
 *
 * Denials and allows are appended to an ordered, SHA-256 chained decision
 * trace that can be replayed as a deterministic wizard-training signal
 * (optional NDJSON journal).  Nothing is compiled in: principal capacity,
 * trace capacity, journal path and the root attestation key all travel in
 * WuBuOSPrincipalCfg.
 *
 * This module deliberately does not implement capability delegation, a
 * permission monitor, sender authentication, or skill admission; it only binds
 * effects to the agent's own principal.
 */
#ifndef WUBU_OS_PRINCIPAL_H
#define WUBU_OS_PRINCIPAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_PRINCIPAL_NAME_MAX     128u
#define WUBU_OS_PRINCIPAL_PATH_MAX     512u
#define WUBU_OS_PRINCIPAL_KEY_BYTES    32u
#define WUBU_OS_PRINCIPAL_TAG_BYTES    32u
#define WUBU_OS_PRINCIPAL_SHA256_BYTES 32u

/* Engine-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_PRINCIPAL_OK         0
#define WUBU_OS_PRINCIPAL_EINVAL     (-40)
#define WUBU_OS_PRINCIPAL_EDENIED    (-41)
#define WUBU_OS_PRINCIPAL_EMISSING   (-42)
#define WUBU_OS_PRINCIPAL_EMISMATCH  (-43)
#define WUBU_OS_PRINCIPAL_EFORGED    (-44)
#define WUBU_OS_PRINCIPAL_EBOUND     (-45)
#define WUBU_OS_PRINCIPAL_EDUP       (-46)
#define WUBU_OS_PRINCIPAL_EFULL      (-47)
#define WUBU_OS_PRINCIPAL_ENOKEY     (-48)
#define WUBU_OS_PRINCIPAL_ETRACE     (-49)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_principals;   /* upper bound on registered principals     */
    uint32_t trace_capacity;   /* retained decision-trace records          */
    char     trace_path[WUBU_OS_PRINCIPAL_PATH_MAX]; /* optional NDJSON    */
    bool     trace_enabled;    /* persist decision trace to disk           */
    bool     sync_on_write;    /* fsync each decision record               */
    uint8_t  root_key[WUBU_OS_PRINCIPAL_KEY_BYTES];  /* attestation key     */
    bool     has_root_key;     /* false => fail closed, refusal to attest  */
} WuBuOSPrincipalCfg;

/* ==========================================================================
 * Principal registry, effect claims and decisions
 * ========================================================================== */

typedef enum {
    WUBU_OS_PRINCIPAL_KIND_AGENT   = 1, /* the agent's own principal       */
    WUBU_OS_PRINCIPAL_KIND_SERVICE = 2, /* a backing service principal     */
    WUBU_OS_PRINCIPAL_KIND_USER    = 3, /* a delegating human principal    */
    WUBU_OS_PRINCIPAL_KIND_SYSTEM  = 4  /* a host/runtime principal        */
} WuBuOSPrincipalKind;

typedef struct {
    uint32_t id;                                  /* 1-based handle, 0 unset  */
    uint8_t  kind;                                /* WuBuOSPrincipalKind      */
    char     name[WUBU_OS_PRINCIPAL_NAME_MAX];    /* stable principal id      */
} WuBuOSPrincipal;

typedef struct {
    uint32_t principal_id;                        /* claimed principal, 0 none */
    char     principal_name[WUBU_OS_PRINCIPAL_NAME_MAX];
    uint32_t effect;                              /* effect code              */
    uint64_t nonce;                               /* per-effect replay token  */
    uint8_t  tag[WUBU_OS_PRINCIPAL_TAG_BYTES];    /* HMAC attestation tag     */
} WuBuOSPrincipalClaim;

typedef enum {
    WUBU_OS_PRINCIPAL_VERDICT_DENY  = 0,
    WUBU_OS_PRINCIPAL_VERDICT_ALLOW = 1
} WuBuOSPrincipalVerdict;

typedef enum {
    WUBU_OS_PRINCIPAL_REASON_MATCH    = 0, /* claim matches bound principal   */
    WUBU_OS_PRINCIPAL_REASON_MISSING  = 1, /* no principal on claim/binding   */
    WUBU_OS_PRINCIPAL_REASON_MISMATCH = 2, /* valid claim for another actor   */
    WUBU_OS_PRINCIPAL_REASON_FORGED   = 3, /* unknown identity or bad tag     */
    WUBU_OS_PRINCIPAL_REASON_INVALID  = 4  /* malformed request               */
} WuBuOSPrincipalReason;

typedef struct {
    uint64_t seq;               /* monotonic decision sequence            */
    uint32_t claimed_principal; /* principal the effect claimed           */
    uint32_t bound_principal;   /* principal bound to the caller, 0 none  */
    uint32_t effect;            /* attributed effect code                 */
    uint64_t nonce;             /* claim replay token                     */
    uint8_t  verdict;           /* WuBuOSPrincipalVerdict                 */
    uint8_t  reason;            /* WuBuOSPrincipalReason                  */
} WuBuOSPrincipalDecision;

typedef struct {
    uint64_t checks;
    uint64_t allowed;
    uint64_t denied;
    uint64_t missing_denied;
    uint64_t mismatched_denied;
    uint64_t forged_denied;
    uint64_t invalid_denied;
    uint64_t trace_records;
    uint64_t trace_dropped;
    uint64_t journal_records;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSPrincipalStats;

typedef struct {
    WuBuOSPrincipalCfg cfg;
    WuBuOSPrincipal *principals;
    uint32_t principal_count;
    uint32_t principal_cap;
    uint32_t bound_id;
    bool     bound;
    uint64_t seq;
    WuBuOSPrincipalDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint8_t  chain[WUBU_OS_PRINCIPAL_SHA256_BYTES];
    int      journal_fd;
    WuBuOSPrincipalStats stats;
    bool     ready;
} WuBuOSPrincipalEngine;

/* ==========================================================================
 * Config and principal registry
 * ========================================================================== */

void wubu_os_principal_default_cfg(WuBuOSPrincipalCfg *cfg);
int  wubu_os_principal_validate_cfg(const WuBuOSPrincipalCfg *cfg);

int  wubu_os_principal_init(WuBuOSPrincipalEngine *engine,
                            const WuBuOSPrincipalCfg *cfg);
void wubu_os_principal_destroy(WuBuOSPrincipalEngine *engine);

int  wubu_os_principal_register(WuBuOSPrincipalEngine *engine,
                                const char *name, uint8_t kind,
                                WuBuOSPrincipal *out);
int  wubu_os_principal_lookup(const WuBuOSPrincipalEngine *engine,
                              const char *name, WuBuOSPrincipal *out);
int  wubu_os_principal_get(const WuBuOSPrincipalEngine *engine,
                           uint32_t principal_id, WuBuOSPrincipal *out);

/* ==========================================================================
 * Binding and effect attribution
 * ========================================================================== */

int  wubu_os_principal_bind(WuBuOSPrincipalEngine *engine,
                            uint32_t principal_id);
int  wubu_os_principal_unbind(WuBuOSPrincipalEngine *engine);
int  wubu_os_principal_bound(const WuBuOSPrincipalEngine *engine,
                             WuBuOSPrincipal *out);

/* Mint an attested claim for a registered principal.  The tag binds the
 * principal identity (id, kind, name), the effect code and the nonce. */
int  wubu_os_principal_claim_issue(const WuBuOSPrincipalEngine *engine,
                                   uint32_t principal_id, uint32_t effect,
                                   uint64_t nonce, WuBuOSPrincipalClaim *out);

/* Fail-closed attribution check.  Returns WUBU_OS_PRINCIPAL_OK only when the
 * claim names a registered, well-attested principal that equals the bound
 * caller principal; every other outcome is a denial with a reason. */
int  wubu_os_principal_authorize(WuBuOSPrincipalEngine *engine,
                                 const WuBuOSPrincipalClaim *claim,
                                 WuBuOSPrincipalDecision *out);

const WuBuOSPrincipalDecision *
     wubu_os_principal_trace_get(const WuBuOSPrincipalEngine *engine,
                                 uint32_t index);
uint32_t wubu_os_principal_trace_count(const WuBuOSPrincipalEngine *engine);
uint64_t wubu_os_principal_trace_digest(const WuBuOSPrincipalEngine *engine);
void wubu_os_principal_stats(const WuBuOSPrincipalEngine *engine,
                             WuBuOSPrincipalStats *out);

const char *wubu_os_principal_reason_name(uint8_t reason);
const char *wubu_os_principal_kind_name(uint8_t kind);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_PRINCIPAL_H */

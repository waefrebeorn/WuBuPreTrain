/*
 * wubu_os_approval_bind.h -- Effect-bound approval binding for irreversible
 *                            WuBuOS effects (catalog WUBU-0818).
 *
 * An irreversible effect is represented by an explicit, canonical
 * WuBuOSApprovalEffect descriptor.  The descriptor is canonicalized and
 * SHA-256 hashed; an approval binds the exact effect digest, a named approver,
 * a policy digest, a one-time nonce and a validity window under an
 * HMAC-SHA256 tag held by this module.
 *
 * Every path fails closed:
 *   - a missing approval is denied before any effect can be released;
 *   - an approval for a different effect is denied (digest mismatch);
 *   - a reused approval is denied (single-use nonce ring);
 *   - a tampered or forged approval is denied (HMAC tag mismatch);
 *   - an expired approval is denied (validity window).
 *
 * The module does not reimplement the irreversible-effect outbox, stepwise
 * permissions, the permission monitor, effect transactions or principal
 * identity.  It is a commit-boundary predicate a release adapter consults
 * immediately before executing a consequential effect, and it records a
 * deterministic allow/deny decision trace usable later as wizard-training
 * signals.
 *
 * Nothing is hardcoded into the policy: the MAC key, trace capacity, replay
 * capacity, validity window and optional NDJSON journal path are carried by
 * WuBuOSApprovalBindCfg and may be overridden from config or command line.
 */
#ifndef WUBU_OS_APPROVAL_BIND_H
#define WUBU_OS_APPROVAL_BIND_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_APPROVAL_PATH_MAX      512u
#define WUBU_OS_APPROVAL_NAME_MAX      64u
#define WUBU_OS_APPROVAL_SHA256_BYTES  32u
#define WUBU_OS_APPROVAL_MAC_BYTES     32u
#define WUBU_OS_APPROVAL_KEY_MAX       64u
#define WUBU_OS_APPROVAL_MIN_KEY_BYTES 16u

/* Engine-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_APPROVAL_OK          0
#define WUBU_OS_APPROVAL_EINVAL     (-30)
#define WUBU_OS_APPROVAL_EMISSING   (-31)
#define WUBU_OS_APPROVAL_EMISMATCH  (-32)
#define WUBU_OS_APPROVAL_EREUSE     (-33)
#define WUBU_OS_APPROVAL_ETAMPER    (-34)
#define WUBU_OS_APPROVAL_EEXPIRED   (-35)
#define WUBU_OS_APPROVAL_EBOUND     (-36)
#define WUBU_OS_APPROVAL_ERELEASE   (-37)
#define WUBU_OS_APPROVAL_EJOURNAL   (-38)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint8_t  key[WUBU_OS_APPROVAL_KEY_MAX]; /* HMAC-SHA256 binding key       */
    uint32_t key_len;                       /* >= MIN_KEY_BYTES              */
    uint32_t trace_capacity;                /* retained decision records     */
    uint32_t replay_capacity;               /* retained consumed nonces      */
    bool     enforce_expiry;                /* enforce the validity window   */
    uint64_t max_validity_window;           /* 0 = no upper bound on window  */
    char     journal_path[WUBU_OS_APPROVAL_PATH_MAX]; /* optional NDJSON     */
    bool     journal_enabled;               /* persist decision trace        */
    bool     sync_on_write;                 /* fsync each decision record    */
} WuBuOSApprovalBindCfg;

/* ==========================================================================
 * Effect descriptors, approvals and decisions
 * ========================================================================== */

typedef struct {
    uint64_t effect_id;                       /* caller-unique effect id     */
    uint32_t kind;                            /* operation kind id           */
    uint32_t target_kind;                     /* target resource kind id     */
    char     target[WUBU_OS_APPROVAL_NAME_MAX]; /* exact target identifier   */
    uint8_t  payload_digest[WUBU_OS_APPROVAL_SHA256_BYTES]; /* payload hash  */
    uint64_t amount;                          /* optional numeric amount     */
} WuBuOSApprovalEffect;

typedef struct {
    uint64_t approval_id;                     /* one-time nonce, non-zero    */
    uint8_t  effect_digest[WUBU_OS_APPROVAL_SHA256_BYTES];
    char     approver[WUBU_OS_APPROVAL_NAME_MAX];
    uint8_t  policy_digest[WUBU_OS_APPROVAL_SHA256_BYTES];
    uint64_t issued_at;                       /* trusted-clock tick          */
    uint64_t expires_at;                      /* exclusive upper bound       */
    uint8_t  tag[WUBU_OS_APPROVAL_MAC_BYTES]; /* HMAC-SHA256 over fields     */
} WuBuOSApproval;

typedef struct {
    uint64_t approval_id;
    const char *approver;
    const uint8_t *policy_digest;             /* optional; NULL = all zero   */
    uint64_t issued_at;
    uint64_t expires_at;
} WuBuOSApprovalRequest;

typedef enum {
    WUBU_OS_APPROVAL_VERDICT_DENY  = 0,
    WUBU_OS_APPROVAL_VERDICT_ALLOW = 1
} WuBuOSApprovalVerdict;

typedef enum {
    WUBU_OS_APPROVAL_REASON_BOUND    = 0, /* approval bound to this effect   */
    WUBU_OS_APPROVAL_REASON_MISSING  = 1, /* no approval supplied            */
    WUBU_OS_APPROVAL_REASON_MISMATCH = 2, /* approval for another effect     */
    WUBU_OS_APPROVAL_REASON_REUSED   = 3, /* approval already consumed       */
    WUBU_OS_APPROVAL_REASON_TAMPERED = 4, /* approval tag/fields invalid     */
    WUBU_OS_APPROVAL_REASON_EXPIRED  = 5, /* approval outside validity window*/
    WUBU_OS_APPROVAL_REASON_INVALID  = 6  /* malformed effect or request     */
} WuBuOSApprovalReason;

typedef struct {
    uint64_t seq;                             /* monotonic decision sequence */
    uint64_t effect_id;
    uint8_t  effect_digest[WUBU_OS_APPROVAL_SHA256_BYTES];
    uint64_t approval_id;
    uint8_t  verdict;                         /* WuBuOSApprovalVerdict       */
    uint8_t  reason;                          /* WuBuOSApprovalReason        */
    uint8_t  released;                        /* 1 only after a successful   */
                                              /* release adapter invocation  */
    uint8_t  reserved;
} WuBuOSApprovalDecision;

typedef struct {
    uint64_t checks;
    uint64_t allowed;
    uint64_t denied;
    uint64_t missing_approval_denied;
    uint64_t mismatched_approval_denied;
    uint64_t reused_approval_denied;
    uint64_t tampered_approval_denied;
    uint64_t expired_approval_denied;
    uint64_t invalid_denied;
    uint64_t released;
    uint64_t release_suppressed;
    uint64_t trace_records;
    uint64_t trace_dropped;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSApprovalStats;

typedef struct {
    WuBuOSApprovalBindCfg cfg;
    uint64_t seq;
    WuBuOSApprovalDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t *consumed;                       /* ring of consumed nonces     */
    uint32_t consumed_count;
    uint32_t consumed_head;
    uint32_t consumed_cap;
    uint64_t chain_digest;
    int      journal_fd;
    WuBuOSApprovalStats stats;
    bool     ready;
} WuBuOSApprovalEngine;

/* Release adapter invoked only after the approval binding succeeds.  The
 * callback must perform the irreversible effect; a non-zero return is
 * reported as WUBU_OS_APPROVAL_ERELEASE and the decision records that the
 * effect was not released. */
typedef int (*WuBuOSApprovalReleaseFn)(void *ctx,
                                       const WuBuOSApprovalEffect *effect,
                                       const WuBuOSApproval *approval);

/* ==========================================================================
 * Config, canonical effect digest and approval issuance
 * ========================================================================== */

void wubu_os_approval_default_cfg(WuBuOSApprovalBindCfg *cfg);
int  wubu_os_approval_validate_cfg(const WuBuOSApprovalBindCfg *cfg);

/* Canonical SHA-256 digest of one exact effect descriptor. */
void wubu_os_approval_effect_digest(const WuBuOSApprovalEffect *effect,
                                    uint8_t out[WUBU_OS_APPROVAL_SHA256_BYTES]);

/* Issue an approval bound to the digest of `effect`.  The approval tag is
 * computed with cfg->key so any later field mutation fails verification. */
int  wubu_os_approval_issue(const WuBuOSApprovalBindCfg *cfg,
                            const WuBuOSApprovalEffect *effect,
                            const WuBuOSApprovalRequest *request,
                            WuBuOSApproval *out);

/* Verify the approval record's HMAC tag and internal shape without consuming
 * it.  Used by the engine and exposed for diagnostics. */
int  wubu_os_approval_verify_record(const WuBuOSApprovalBindCfg *cfg,
                                    const WuBuOSApproval *approval);

bool wubu_os_approval_is_missing(const WuBuOSApproval *approval);

/* ==========================================================================
 * Commit-boundary controller
 * ========================================================================== */

int  wubu_os_approval_init(WuBuOSApprovalEngine *engine,
                           const WuBuOSApprovalBindCfg *cfg);
void wubu_os_approval_destroy(WuBuOSApprovalEngine *engine);

/* Verify and consume the approval for this exact effect.  Returns
 * WUBU_OS_APPROVAL_OK only when the approval is bound to the effect digest,
 * untampered, unexpired and unused; every other outcome is a fail-closed
 * denial that leaves the effect unreleased. */
int  wubu_os_approval_authorize(WuBuOSApprovalEngine *engine,
                                const WuBuOSApprovalEffect *effect,
                                const WuBuOSApproval *approval,
                                uint64_t now,
                                WuBuOSApprovalDecision *out);

/* Authorize, and only on success invoke release_fn exactly once.  On any
 * authorization failure release_fn is never invoked.  An approval is consumed
 * even if release_fn subsequently fails, so it cannot be replayed. */
int  wubu_os_approval_commit(WuBuOSApprovalEngine *engine,
                             const WuBuOSApprovalEffect *effect,
                             const WuBuOSApproval *approval,
                             uint64_t now,
                             WuBuOSApprovalReleaseFn release_fn,
                             void *release_ctx,
                             WuBuOSApprovalDecision *out);

const WuBuOSApprovalDecision *
     wubu_os_approval_trace_get(const WuBuOSApprovalEngine *engine,
                                uint32_t index);
uint32_t wubu_os_approval_trace_count(const WuBuOSApprovalEngine *engine);
uint64_t wubu_os_approval_trace_digest(const WuBuOSApprovalEngine *engine);
void wubu_os_approval_stats(const WuBuOSApprovalEngine *engine,
                            WuBuOSApprovalStats *out);

const char *wubu_os_approval_reason_name(uint8_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_APPROVAL_BIND_H */
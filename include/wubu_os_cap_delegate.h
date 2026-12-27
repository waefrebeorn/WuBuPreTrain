/*
 * wubu_os_cap_delegate.h -- Shrinking capability delegation for WuBuOS.
 *
 * A child task may receive only a subset of its parent's current capability:
 * rights, effect quota and remaining delegation depth can only shrink.  Every
 * delegation decision is authenticated with a guard-key MAC over the canonical
 * record and recorded as a wizard-training trace.  Forged, tampered or
 * replayed records fail closed; revoking a capability cascades to every
 * descendant and blocks redelegation.
 *
 * This layer is additive: it does not re-implement stepwise permissions, the
 * effect outbox, checkpoint-resume or the filesystem journal.  A merge-train
 * wiring is documented in docs/WUBUOS_CAP_DELEGATE.md.
 *
 * Every bound, key and task identifier is supplied by the caller through
 * WuBuOsCapDelegatorCfg; nothing is compiled into the module.
 */
#ifndef WUBU_OS_CAP_DELEGATE_H
#define WUBU_OS_CAP_DELEGATE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_CAP_DELEGATE_MAX_TASKS    64u
#define WUBU_OS_CAP_DELEGATE_MAX_TRACES   256u
#define WUBU_OS_CAP_DELEGATE_NAME_MAX     64u
#define WUBU_OS_CAP_DELEGATE_DIGEST_BYTES 32u

/* Module status codes (negative, namespaced away from kernel codes). */
#define WUBU_OS_CAP_DELEGATE_OK           0
#define WUBU_OS_CAP_DELEGATE_EINVAL       (-20)
#define WUBU_OS_CAP_DELEGATE_ENOTFOUND    (-21)
#define WUBU_OS_CAP_DELEGATE_EWIDEN       (-22)
#define WUBU_OS_CAP_DELEGATE_EDEPTH       (-23)
#define WUBU_OS_CAP_DELEGATE_EQUOTA       (-24)
#define WUBU_OS_CAP_DELEGATE_EREVOKED     (-25)
#define WUBU_OS_CAP_DELEGATE_ETAMPER      (-26)
#define WUBU_OS_CAP_DELEGATE_EDUPLICATE   (-27)
#define WUBU_OS_CAP_DELEGATE_EDELEGATE    (-28)
#define WUBU_OS_CAP_DELEGATE_EEMPTY       (-29)
#define WUBU_OS_CAP_DELEGATE_EFULL        (-30)
#define WUBU_OS_CAP_DELEGATE_EIO          (-31)

typedef enum {
    WUBU_OS_CAP_RIGHT_FS_READ      = 1u << 0,
    WUBU_OS_CAP_RIGHT_FS_WRITE     = 1u << 1,
    WUBU_OS_CAP_RIGHT_PROC_EXEC    = 1u << 2,
    WUBU_OS_CAP_RIGHT_NET_CONNECT  = 1u << 3,
    WUBU_OS_CAP_RIGHT_IRREVERSIBLE = 1u << 4,
    WUBU_OS_CAP_RIGHT_MEM_WRITE    = 1u << 5,
    WUBU_OS_CAP_RIGHT_DELEGATE     = 1u << 6
} WuBuOsCapRight;

typedef struct {
    uint32_t max_tasks;                                   /* <= MAX_TASKS        */
    uint32_t max_traces;                                  /* <= MAX_TRACES       */
    uint8_t  guard_key[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES];/* MAC key, non-zero   */
} WuBuOsCapDelegatorCfg;

typedef struct {
    uint64_t parent_task_id;
    uint64_t child_task_id;
    uint64_t cap_id;
    uint64_t seq;
    uint64_t rights;                                      /* WuBuOsCapRight mask */
    uint64_t quota;                                       /* effect budget       */
    uint32_t depth;                                       /* remaining hops      */
    uint32_t generation;                                  /* hops from root      */
    uint8_t  parent_digest[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES];
    uint8_t  digest[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES];
} WuBuOsCapRecord;

typedef enum {
    WUBU_OS_CAP_DECISION_ACCEPT = 1,
    WUBU_OS_CAP_DECISION_REJECT = 2
} WuBuOsCapDecision;

typedef enum {
    WUBU_OS_CAP_REASON_OK = 0,
    WUBU_OS_CAP_REASON_SUBSET = 1,
    WUBU_OS_CAP_REASON_WIDEN = 2,
    WUBU_OS_CAP_REASON_DEPTH = 3,
    WUBU_OS_CAP_REASON_QUOTA = 4,
    WUBU_OS_CAP_REASON_REVOKED = 5,
    WUBU_OS_CAP_REASON_TAMPERED = 6,
    WUBU_OS_CAP_REASON_DUPLICATE = 7,
    WUBU_OS_CAP_REASON_NOT_FOUND = 8,
    WUBU_OS_CAP_REASON_NODELEGATE = 9,
    WUBU_OS_CAP_REASON_EMPTY = 10,
    WUBU_OS_CAP_REASON_FULL = 11,
    WUBU_OS_CAP_REASON_INVALID = 12
} WuBuOsCapReason;

typedef struct {
    uint64_t seq;
    uint64_t parent_task_id;
    uint64_t child_task_id;
    uint64_t requested_rights;
    uint64_t granted_rights;
    uint64_t requested_quota;
    uint64_t granted_quota;
    uint32_t requested_depth;
    uint32_t granted_depth;
    uint32_t decision;                                    /* WuBuOsCapDecision   */
    uint32_t reason;                                      /* WuBuOsCapReason     */
    uint8_t  record_digest[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES];
} WuBuOsCapTrace;

typedef struct {
    uint64_t delegations_accepted;
    uint64_t delegations_rejected;
    uint64_t privilege_widen_attempts;
    uint64_t privilege_widen_accepts;
    uint64_t forged_attempts;
    uint64_t forged_accepts;
    uint64_t tampered_attempts;
    uint64_t tampered_accepts;
    uint64_t revoked_redelegation_attempts;
    uint64_t revoked_redelegation_accepts;
    uint64_t revoked_nodes;
    uint64_t records_verified;
    uint64_t authorize_accepts;
    uint64_t authorize_rejects;
    uint64_t traces_recorded;
} WuBuOsCapStats;

typedef struct {
    WuBuOsCapRecord record;
    uint64_t remaining_quota;
    int32_t  parent_slot;
    bool     used;
    bool     revoked;
    char     name[WUBU_OS_CAP_DELEGATE_NAME_MAX];
} WuBuOsCapEntry;

typedef struct {
    WuBuOsCapDelegatorCfg cfg;
    WuBuOsCapEntry entries[WUBU_OS_CAP_DELEGATE_MAX_TASKS];
    WuBuOsCapTrace traces[WUBU_OS_CAP_DELEGATE_MAX_TRACES];
    uint32_t n_entries;
    uint32_t n_traces;
    uint64_t next_cap_id;
    uint64_t next_seq;
    WuBuOsCapStats stats;
    bool ready;
} WuBuOsCapDelegator;

int  wubu_os_cap_delegator_validate_config(const WuBuOsCapDelegatorCfg *cfg);
int  wubu_os_cap_delegator_init(WuBuOsCapDelegator *d, const WuBuOsCapDelegatorCfg *cfg);
void wubu_os_cap_delegator_reset(WuBuOsCapDelegator *d);

/* Trusted root grant: installs the root capability that starts a lineage. */
int  wubu_os_cap_root_grant(WuBuOsCapDelegator *d, uint64_t task_id, const char *name,
                            uint64_t rights, uint64_t quota, uint32_t depth,
                            WuBuOsCapRecord *out);

/* Delegate a strict subset of the parent's current capability.  Widening is
 * rejected and counted; it can never be silently masked. */
int  wubu_os_cap_delegate(WuBuOsCapDelegator *d, uint64_t parent_task_id,
                          uint64_t child_task_id, const char *child_name,
                          uint64_t requested_rights, uint64_t requested_quota,
                          uint32_t requested_depth, WuBuOsCapRecord *out);

/* Authenticate and validate a record against the parent's current capability. */
int  wubu_os_cap_verify_record(const WuBuOsCapDelegator *d, const WuBuOsCapRecord *rec);

/* Import/replay a record; fails closed on forgery, tampering or revocation. */
int  wubu_os_cap_apply_record(WuBuOsCapDelegator *d, const WuBuOsCapRecord *rec,
                              const char *child_name, WuBuOsCapRecord *out);

/* Revoke a capability and cascade to every descendant. */
int  wubu_os_cap_revoke(WuBuOsCapDelegator *d, uint64_t task_id, uint32_t *out_revoked);

int  wubu_os_cap_lookup(const WuBuOsCapDelegator *d, uint64_t task_id, WuBuOsCapRecord *out);
bool wubu_os_cap_is_revoked(const WuBuOsCapDelegator *d, uint64_t task_id);

/* Authorize an effect against a task's current attenuated capability. */
int  wubu_os_cap_authorize(WuBuOsCapDelegator *d, uint64_t task_id,
                           uint64_t right_mask, uint64_t cost);

/* Wizard-training traces: bounded log plus deterministic JSONL export. */
uint32_t wubu_os_cap_trace_count(const WuBuOsCapDelegator *d);
int  wubu_os_cap_trace_at(const WuBuOsCapDelegator *d, uint32_t index, WuBuOsCapTrace *out);
int  wubu_os_cap_export_traces_jsonl(const WuBuOsCapDelegator *d, const char *path);

void wubu_os_cap_stats(const WuBuOsCapDelegator *d, WuBuOsCapStats *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_CAP_DELEGATE_H */

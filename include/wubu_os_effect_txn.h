/*
 * wubu_os_effect_txn.h -- Concurrency control for concurrent wubuos effects.
 *
 * A transaction groups effects that must settle together on named resources.
 * Every transaction records a read set plus a staged effect set; a commit is
 * validated against per-resource versions (optimistic concurrency control)
 * before any effect is applied.  Optional exclusive resource locks provide a
 * pessimistic path for callers that need to block conflicting work.  Because
 * validation runs for the whole footprint before touching resource state, a
 * conflicting commit is aborted with no partial effect, and an explicit abort
 * discards the staging area without mutating resource state.
 *
 * This is the settlement-decision layer, not a journal, outbox, or memory
 * version store: callers compose it with the effect outbox so irreversible
 * actions release only after wubu_os_effect_txn_commit succeeds.  The
 * append-only decision trace is deterministic and usable as wizard-training
 * supervision.
 *
 * All bounds are supplied by WuBuOSEffectTxnConfig; nothing is compiled in.
 */
#ifndef WUBU_OS_EFFECT_TXN_H
#define WUBU_OS_EFFECT_TXN_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_EFFECT_TXN_NAME_MAX       64u
#define WUBU_OS_EFFECT_TXN_PAYLOAD_MAX    256u
#define WUBU_OS_EFFECT_TXN_MAX_RESOURCES  64u
#define WUBU_OS_EFFECT_TXN_MAX_TXNS       16u
#define WUBU_OS_EFFECT_TXN_MAX_READS      16u
#define WUBU_OS_EFFECT_TXN_MAX_EFFECTS    8u
#define WUBU_OS_EFFECT_TXN_MAX_LOCKS      8u
#define WUBU_OS_EFFECT_TXN_MAX_TRACE      1024u

#define WUBU_OS_EFFECT_TXN_OK         0
#define WUBU_OS_EFFECT_TXN_EINVAL    (-1)
#define WUBU_OS_EFFECT_TXN_ENOMEM    (-2)
#define WUBU_OS_EFFECT_TXN_ECAP      (-3)
#define WUBU_OS_EFFECT_TXN_ESTATE    (-4)
#define WUBU_OS_EFFECT_TXN_ECONFLICT (-5)
#define WUBU_OS_EFFECT_TXN_EBUSY     (-6)
#define WUBU_OS_EFFECT_TXN_ENOENT    (-7)

typedef enum {
    WUBU_OS_EFFECT_TXN_STATE_OPEN = 0,
    WUBU_OS_EFFECT_TXN_STATE_SEALED = 1,
    WUBU_OS_EFFECT_TXN_STATE_COMMITTED = 2,
    WUBU_OS_EFFECT_TXN_STATE_ABORTED = 3
} WuBuOSEffectTxnState;

typedef enum {
    WUBU_OS_EFFECT_TXN_DECISION_NONE = 0,
    WUBU_OS_EFFECT_TXN_DECISION_COMMIT = 1,
    WUBU_OS_EFFECT_TXN_DECISION_CONFLICT_ABORT = 2,
    WUBU_OS_EFFECT_TXN_DECISION_EXPLICIT_ABORT = 3
} WuBuOSEffectTxnDecision;

typedef enum {
    WUBU_OS_EFFECT_TXN_EVENT_BEGIN = 1,
    WUBU_OS_EFFECT_TXN_EVENT_READ = 2,
    WUBU_OS_EFFECT_TXN_EVENT_LOCK = 3,
    WUBU_OS_EFFECT_TXN_EVENT_LOCK_FAIL = 4,
    WUBU_OS_EFFECT_TXN_EVENT_UNLOCK = 5,
    WUBU_OS_EFFECT_TXN_EVENT_STAGE = 6,
    WUBU_OS_EFFECT_TXN_EVENT_SEAL = 7,
    WUBU_OS_EFFECT_TXN_EVENT_COMMIT = 8,
    WUBU_OS_EFFECT_TXN_EVENT_ABORT = 9,
    WUBU_OS_EFFECT_TXN_EVENT_CONFLICT_ABORT = 10
} WuBuOSEffectTxnEvent;

typedef struct {
    size_t max_resources;        /* distinct named resources tracked          */
    size_t max_transactions;     /* concurrent transaction slots              */
    size_t max_reads_per_txn;    /* read-set entries per transaction          */
    size_t max_effects_per_txn;  /* staged effects per transaction            */
    size_t max_locks_per_txn;    /* exclusive locks held per transaction      */
    size_t max_name_bytes;       /* resource-name capacity including NUL      */
    size_t max_payload_bytes;    /* staged effect payload capacity            */
    size_t max_trace_entries;    /* decision-trace capacity                   */
} WuBuOSEffectTxnConfig;

typedef struct {
    bool present;
    char name[WUBU_OS_EFFECT_TXN_NAME_MAX];
    uint64_t version;
    uint64_t commit_count;
    uint64_t last_txn_id;
    uint64_t last_effect_id;
    uint64_t last_idempotency_key;
    size_t payload_len;
    uint8_t payload[WUBU_OS_EFFECT_TXN_PAYLOAD_MAX];
} WuBuOSEffectTxnResource;

typedef struct {
    uint64_t version;
    uint64_t commit_count;
    uint64_t last_txn_id;
    uint64_t last_effect_id;
    uint64_t last_idempotency_key;
    size_t payload_len;
    const uint8_t *payload;      /* valid until the next commit or destroy */
} WuBuOSEffectTxnResourceView;

typedef struct {
    uint64_t seq;
    uint64_t epoch;
    uint64_t txn_id;
    uint32_t event;              /* WuBuOSEffectTxnEvent                     */
    uint32_t resource_index;
    uint64_t observed_version;
    uint64_t effect_id;
    char resource[WUBU_OS_EFFECT_TXN_NAME_MAX];
} WuBuOSEffectTxnTraceEntry;

typedef struct {
    uint64_t transactions_begun;
    uint64_t transactions_committed;
    uint64_t transactions_aborted;
    uint64_t conflicting_commit_rejected;
    uint64_t effects_staged;
    uint64_t effects_committed;
    uint64_t effects_discarded;
    uint64_t read_conflicts;
    uint64_t write_conflicts;
    uint64_t lock_contentions;
    uint64_t partial_abort_effects;   /* invariant: stays zero             */
    uint64_t trace_events;
    uint64_t trace_overflow;
} WuBuOSEffectTxnStats;

typedef struct {
    uint32_t resource_index;
    uint64_t observed_version;
} WuBuOSEffectTxnRead;

typedef struct {
    uint32_t resource_index;
    uint64_t effect_id;
    uint64_t idempotency_key;
    uint64_t observed_version;
    size_t payload_len;
    uint8_t payload[WUBU_OS_EFFECT_TXN_PAYLOAD_MAX];
} WuBuOSEffectTxnEffect;

typedef struct {
    bool used;
    uint64_t txn_id;
    uint64_t epoch;
    uint32_t state;              /* WuBuOSEffectTxnState                     */
    uint32_t decision;           /* WuBuOSEffectTxnDecision                  */
    size_t read_count;
    WuBuOSEffectTxnRead reads[WUBU_OS_EFFECT_TXN_MAX_READS];
    size_t effect_count;
    WuBuOSEffectTxnEffect effects[WUBU_OS_EFFECT_TXN_MAX_EFFECTS];
    size_t lock_count;
    uint32_t locks[WUBU_OS_EFFECT_TXN_MAX_LOCKS];
} WuBuOSEffectTxnSlot;

/* Opaque storage is exposed only so callers can stack-allocate the manager.
 * Use the API, never the fields directly. */
typedef struct {
    WuBuOSEffectTxnConfig cfg;
    WuBuOSEffectTxnResource *resources;
    size_t resource_count;
    WuBuOSEffectTxnSlot *slots;
    size_t slot_capacity;
    WuBuOSEffectTxnTraceEntry *trace;
    size_t trace_count;
    uint64_t next_epoch;
    uint64_t next_trace_seq;
    WuBuOSEffectTxnStats stats;
    pthread_mutex_t mutex;
    bool ready;
} WuBuOSEffectTxn;

void  wubu_os_effect_txn_default_config(WuBuOSEffectTxnConfig *cfg);
int   wubu_os_effect_txn_validate_config(const WuBuOSEffectTxnConfig *cfg);
int   wubu_os_effect_txn_init(WuBuOSEffectTxn *mgr,
                              const WuBuOSEffectTxnConfig *cfg);
void  wubu_os_effect_txn_destroy(WuBuOSEffectTxn *mgr);

/* Begin a transaction.  A completed slot may be reused; the returned index is
 * valid until that slot is recycled. */
int   wubu_os_effect_txn_begin(WuBuOSEffectTxn *mgr, uint64_t txn_id,
                               size_t *out_index);
int   wubu_os_effect_txn_read(WuBuOSEffectTxn *mgr, size_t txn_index,
                              const char *resource);
int   wubu_os_effect_txn_lock(WuBuOSEffectTxn *mgr, size_t txn_index,
                              const char *resource);
int   wubu_os_effect_txn_unlock(WuBuOSEffectTxn *mgr, size_t txn_index,
                                const char *resource);
int   wubu_os_effect_txn_stage(WuBuOSEffectTxn *mgr, size_t txn_index,
                               uint64_t effect_id, uint64_t idempotency_key,
                               const char *resource,
                               const void *payload, size_t payload_len);
int   wubu_os_effect_txn_seal(WuBuOSEffectTxn *mgr, size_t txn_index);
int   wubu_os_effect_txn_commit(WuBuOSEffectTxn *mgr, size_t txn_index);
int   wubu_os_effect_txn_abort(WuBuOSEffectTxn *mgr, size_t txn_index);

int   wubu_os_effect_txn_state(const WuBuOSEffectTxn *mgr, size_t txn_index,
                               WuBuOSEffectTxnState *out_state,
                               WuBuOSEffectTxnDecision *out_decision);
int   wubu_os_effect_txn_resource_view(const WuBuOSEffectTxn *mgr,
                                       const char *resource,
                                       WuBuOSEffectTxnResourceView *out);
size_t wubu_os_effect_txn_trace_count(const WuBuOSEffectTxn *mgr);
int   wubu_os_effect_txn_trace_export(const WuBuOSEffectTxn *mgr,
                                      char *buf, size_t cap, size_t *out_len);
uint64_t wubu_os_effect_txn_trace_digest(const WuBuOSEffectTxn *mgr);
void  wubu_os_effect_txn_stats(const WuBuOSEffectTxn *mgr,
                               WuBuOSEffectTxnStats *out);

const char *wubu_os_effect_txn_state_name(WuBuOSEffectTxnState state);
const char *wubu_os_effect_txn_decision_name(WuBuOSEffectTxnDecision decision);
const char *wubu_os_effect_txn_event_name(WuBuOSEffectTxnEvent event);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_EFFECT_TXN_H */

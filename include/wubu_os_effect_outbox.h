/*
 * wubu_os_effect_outbox.h -- Irreversible-effect outbox for wubuos semantic
 * transactions.
 *
 * Reversible local mutations may proceed in shadow state.  Outward-facing
 * irreversible effects (send, publish, external command) are classified by a
 * caller-supplied policy and staged in this outbox until an explicit commit.
 * Abort discards staged effects without invoking the release callback.  The
 * append-only log is fail-closed: a torn record or a record whose CRC does not
 * match is rejected instead of silently repaired.
 *
 * The log uses fixed tags (not versioned formats): "WEOX" record header,
 * "WEOC" commit trailer.  Every bound is supplied by WuBuOSEffectOutboxCfg and
 * every classification/release decision is a callback.
 */
#ifndef WUBU_OS_EFFECT_OUTBOX_H
#define WUBU_OS_EFFECT_OUTBOX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_EFFECT_OUTBOX_PATH_MAX 512u

#define WUBU_OS_EFFECT_OUTBOX_OK        0
#define WUBU_OS_EFFECT_OUTBOX_EINVAL    (-1)
#define WUBU_OS_EFFECT_OUTBOX_ENOMEM    (-2)
#define WUBU_OS_EFFECT_OUTBOX_EIO       (-3)
#define WUBU_OS_EFFECT_OUTBOX_ECRC      (-4)
#define WUBU_OS_EFFECT_OUTBOX_ETORN     (-5)
#define WUBU_OS_EFFECT_OUTBOX_ESTATE    (-6)
#define WUBU_OS_EFFECT_OUTBOX_ECAP      (-7)
#define WUBU_OS_EFFECT_OUTBOX_EDUP      (-8)
#define WUBU_OS_EFFECT_OUTBOX_ENOENT    (-9)

typedef enum {
    WUBU_OS_EFFECT_CLASS_REVERSIBLE = 1,
    WUBU_OS_EFFECT_CLASS_IRREVERSIBLE = 2
} WuBuOSEffectClass;

typedef enum {
    WUBU_OS_EFFECT_STATUS_STAGED = 1,
    WUBU_OS_EFFECT_STATUS_RELEASED = 2,
    WUBU_OS_EFFECT_STATUS_DISCARDED = 3
} WuBuOSEffectStatus;

typedef enum {
    WUBU_OS_EFFECT_OUTBOX_OPEN = 0,
    WUBU_OS_EFFECT_OUTBOX_COMMITTED = 1,
    WUBU_OS_EFFECT_OUTBOX_ABORTED = 2
} WuBuOSEffectOutboxState;

typedef struct {
    /* Caller's classification policy.  Must return a valid WuBuOSEffectClass;
     * any other value fails closed and the effect is rejected. */
    WuBuOSEffectClass (*classify)(void *ctx, const char *sink,
                                 const char *payload, size_t payload_len);
    void *classify_ctx;

    size_t max_effects;                  /* maximum staged irreversible effects */
    size_t max_payload_bytes;            /* per-effect payload bound            */
    size_t max_sink_bytes;               /* per-effect sink-name bound          */
    size_t log_max_bytes;                /* persistent log size bound           */
    bool   sync_on_write;                /* fsync staged/released log records   */
    uint64_t transaction_id;             /* echoed into wizard-training traces  */
    char   log_path[WUBU_OS_EFFECT_OUTBOX_PATH_MAX]; /* empty = memory only   */
} WuBuOSEffectOutboxCfg;

typedef struct {
    uint64_t effect_id;
    uint64_t idempotency_key;
    WuBuOSEffectClass effect_class;
    WuBuOSEffectStatus status;
    const char *sink;                    /* NUL-terminated view                */
    const char *payload;                 /* view; valid during callback/query  */
    size_t payload_len;
} WuBuOSEffectRecord;

typedef struct {
    uint64_t staged_irreversible;
    uint64_t passed_through_reversible;
    uint64_t rejected_effects;
    uint64_t released_effects;
    uint64_t discarded_effects;
    uint64_t log_records_written;
    uint64_t log_bytes_written;
    uint64_t duplicate_release_prevented;
    uint64_t replay_records;
    uint64_t replay_staged;
    uint64_t replay_released;
    uint64_t replay_discarded;
} WuBuOSEffectOutboxStats;

typedef struct {
    uint64_t records;
    uint64_t staged;
    uint64_t released;
    uint64_t discarded;
    uint64_t bytes;
    uint64_t digest;
    WuBuOSEffectOutboxState state;
    bool     torn;
    bool     corrupt;
    int      error;
} WuBuOSEffectOutboxReplayReport;

/* Opaque entry storage is exposed only so callers can stack-allocate the
 * outbox handle.  Use the API, never the fields directly. */
typedef struct {
    uint64_t seq;
    uint64_t effect_id;
    uint64_t idempotency_key;
    WuBuOSEffectClass effect_class;
    WuBuOSEffectStatus status;
    char *sink;
    size_t sink_len;
    char *payload;
    size_t payload_len;
} WuBuOSEffectOutboxEntry;

typedef struct {
    WuBuOSEffectOutboxCfg cfg;
    WuBuOSEffectOutboxEntry *entries;
    size_t count;
    size_t capacity;
    uint64_t next_seq;
    WuBuOSEffectOutboxState state;
    int log_fd;
    size_t log_bytes;
    WuBuOSEffectOutboxStats stats;
    bool ready;
} WuBuOSEffectOutbox;

/* Callback that performs the outward-facing action.  Return 0 on success.
 * Called at most once per staged effect, and only from commit. */
typedef int (*WuBuOSEffectReleaseFn)(void *ctx, const WuBuOSEffectRecord *record);

void wubu_os_effect_outbox_default_config(WuBuOSEffectOutboxCfg *cfg);
int  wubu_os_effect_outbox_validate_config(const WuBuOSEffectOutboxCfg *cfg);

/* Fresh in-memory or file-backed transaction.  A non-empty log path must not
 * already exist; use replay to reopen an existing log. */
int  wubu_os_effect_outbox_init(WuBuOSEffectOutbox *outbox,
                                const WuBuOSEffectOutboxCfg *cfg);
void wubu_os_effect_outbox_destroy(WuBuOSEffectOutbox *outbox);

/* Submit an effect intent.  Reversible effects pass through without staging;
 * irreversible effects are appended to the outbox log as STAGED.  The applied
 * class is written to out_class when non-NULL. */
int  wubu_os_effect_outbox_submit(WuBuOSEffectOutbox *outbox,
                                  uint64_t effect_id,
                                  uint64_t idempotency_key,
                                  const char *sink,
                                  const char *payload, size_t payload_len,
                                  WuBuOSEffectClass *out_class);

/* Release staged irreversible effects exactly once and seal the transaction. */
int  wubu_os_effect_outbox_commit(WuBuOSEffectOutbox *outbox,
                                  WuBuOSEffectReleaseFn release, void *ctx);

/* Discard every staged effect without invoking the release callback. */
int  wubu_os_effect_outbox_abort(WuBuOSEffectOutbox *outbox);

/* Rebuild an outbox by deterministically replaying its log.  The release
 * callback is never invoked during replay.  Torn or tampered records make
 * replay fail closed. */
int  wubu_os_effect_outbox_replay(WuBuOSEffectOutbox *outbox,
                                  const WuBuOSEffectOutboxCfg *cfg,
                                  WuBuOSEffectOutboxReplayReport *report);

size_t wubu_os_effect_outbox_count(const WuBuOSEffectOutbox *outbox);
int  wubu_os_effect_outbox_get(const WuBuOSEffectOutbox *outbox, size_t index,
                               WuBuOSEffectRecord *out);
int  wubu_os_effect_outbox_state(const WuBuOSEffectOutbox *outbox,
                                 WuBuOSEffectOutboxState *out_state);
uint64_t wubu_os_effect_outbox_digest(const WuBuOSEffectOutbox *outbox);
void wubu_os_effect_outbox_stats(const WuBuOSEffectOutbox *outbox,
                                 WuBuOSEffectOutboxStats *out);

/* Deterministic JSON-lines trace of staged/committed effects for later use as
 * wizard-training supervision.  Returns ECAP when the output buffer is short. */
int  wubu_os_effect_outbox_trace_export(const WuBuOSEffectOutbox *outbox,
                                        char *buf, size_t cap, size_t *out_len);

const char *wubu_os_effect_class_name(WuBuOSEffectClass effect_class);
const char *wubu_os_effect_status_name(WuBuOSEffectStatus status);
const char *wubu_os_effect_outbox_state_name(WuBuOSEffectOutboxState state);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_EFFECT_OUTBOX_H */

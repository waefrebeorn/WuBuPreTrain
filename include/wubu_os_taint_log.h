/*
 * wubu_os_taint_log.h -- Pre-effect hash-chained taint log for WuBuOS.
 *
 * Two composable primitives for the wubuos reference monitor:
 *
 *   1. A taint gate: bytes from untrusted sources (fetched pages, file reads,
 *      extension results) are registered per task.  An effect whose typed
 *      arguments overlap that taint under any configured byte window is held
 *      unless an operator review covers (task_id, argument digest).
 *   2. A pre-effect hash-chained log: every gate decision (allowed, denied or
 *      reviewed) is appended as a SHA-256 hash-chained record and made durable
 *      BEFORE the effect is allowed to run.  If the log cannot be appended or
 *      its existing chain does not verify, the effect is denied (fail-closed).
 *
 * The log is deterministic evidence for wizard training: replay verifies the
 * entire chain, reconstructs review state and emits a stable replay digest.
 *
 * Every bound, window and path is carried by WuBuOSTaintLogCfg; nothing is
 * compiled into the module.
 */
#ifndef WUBU_OS_TAINT_LOG_H
#define WUBU_OS_TAINT_LOG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_os.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_TAINT_LOG_PATH_MAX     512u
#define WUBU_OS_TAINT_LOG_NAME_MAX     128u
#define WUBU_OS_TAINT_LOG_HASH_BYTES   32u
#define WUBU_OS_TAINT_LOG_MAX_WINDOWS  8u
#define WUBU_OS_TAINT_LOG_MAX_RECORDS  64u

/* Taint-log status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_ETAINT_ENOTFOUND (-20)
#define WUBU_OS_ETAINT_ECHAIN    (-21)
#define WUBU_OS_ETAINT_ELOG      (-22)
#define WUBU_OS_ETAINT_EBOUND    (-23)
#define WUBU_OS_ETAINT_EDENIED   (-24)

typedef enum {
    WUBU_OS_TAINT_DECISION_DENY  = 0,
    WUBU_OS_TAINT_DECISION_ALLOW = 1
} WuBuOSTaintDecision;

typedef enum {
    WUBU_OS_TAINT_REASON_NONE   = 0,
    WUBU_OS_TAINT_REASON_TAINT  = 1,
    WUBU_OS_TAINT_REASON_PRELOG = 2,
    WUBU_OS_TAINT_REASON_CHAIN  = 3
} WuBuOSTaintReason;

typedef struct {
    char     log_path[WUBU_OS_TAINT_LOG_PATH_MAX];
    uint32_t windows[WUBU_OS_TAINT_LOG_MAX_WINDOWS]; /* overlap windows, bytes   */
    uint32_t window_count;                           /* 1..MAX_WINDOWS           */
    uint32_t max_taint_entries;                      /* bounded taint source set */
    size_t   max_taint_bytes;                        /* total retained taint cap */
    size_t   max_effect_id_bytes;                    /* effect id cap            */
    size_t   max_args_bytes;                         /* gated argument cap       */
    bool     sync_on_write;                          /* fsync pre-effect record  */
    bool     verify_chain_on_gate;                   /* re-verify chain on append */
} WuBuOSTaintLogCfg;

typedef struct {
    const char *task_id;      /* required, non-empty                     */
    const char *effect_id;    /* required, non-empty, bounded            */
    uint32_t    effect_kind;  /* caller-defined operation tag            */
    const void *args;         /* typed effect arguments (may be NULL)    */
    size_t      args_len;     /* argument byte length                    */
} WuBuOSTaintEffect;

typedef struct {
    WuBuOSTaintDecision decision;
    WuBuOSTaintReason   reason;
    bool                tainted;
    bool                reviewed;
    bool                logged;
    uint64_t            seq;
    uint8_t             arg_digest[WUBU_OS_TAINT_LOG_HASH_BYTES];
    uint8_t             record_hash[WUBU_OS_TAINT_LOG_HASH_BYTES];
} WuBuOSTaintGateResult;

typedef struct {
    uint64_t records;
    uint64_t allowed;
    uint64_t denied;
    uint64_t tainted;
    uint64_t reviewed;
    uint64_t review_records;
    uint64_t seq_errors;
    uint64_t hash_errors;
    uint8_t  head_hash[WUBU_OS_TAINT_LOG_HASH_BYTES];
    uint8_t  replay_digest[WUBU_OS_TAINT_LOG_HASH_BYTES];
    bool     ok;
    bool     broken;
} WuBuOSTaintReplayReport;

typedef struct {
    uint64_t gate_calls;
    uint64_t allowed;
    uint64_t denied;
    uint64_t tainted;
    uint64_t reviewed_allowed;
    uint64_t prelog_failures;
    uint64_t chain_failures;
} WuBuOSTaintStats;

typedef struct {
    char     task_id[WUBU_OS_TAINT_LOG_NAME_MAX];
    uint8_t  digest[WUBU_OS_TAINT_LOG_HASH_BYTES];
    uint8_t *bytes;
    size_t   len;
} WuBuOSTaintEntry;

typedef struct {
    char    task_id[WUBU_OS_TAINT_LOG_NAME_MAX];
    uint8_t arg_digest[WUBU_OS_TAINT_LOG_HASH_BYTES];
} WuBuOSTaintReview;

typedef struct {
    WuBuOSTaintLogCfg cfg;
    int      fd;
    uint64_t offset;
    uint64_t next_seq;
    uint8_t  head_hash[WUBU_OS_TAINT_LOG_HASH_BYTES];
    WuBuOSTaintEntry *taint;
    uint32_t taint_count;
    size_t   taint_bytes;
    WuBuOSTaintReview *reviews;
    uint32_t review_count;
    uint32_t review_cap;
    WuBuOSTaintStats stats;
    bool     ready;
    bool     fail_closed;
} WuBuOSTaintLog;

void  wubu_os_taint_log_default_config(WuBuOSTaintLogCfg *cfg);
int   wubu_os_taint_log_validate_config(const WuBuOSTaintLogCfg *cfg);
int   wubu_os_taint_log_init(WuBuOSTaintLog *log, const WuBuOSTaintLogCfg *cfg);
void  wubu_os_taint_log_destroy(WuBuOSTaintLog *log);

/* Register untrusted bytes for a task; returns their SHA-256 digest. */
int   wubu_os_taint_register(WuBuOSTaintLog *log, const char *task_id,
                             const void *data, size_t len,
                             uint8_t out_digest[WUBU_OS_TAINT_LOG_HASH_BYTES]);

/* Operator review of one effect (task_id + argument digest); hash-chained. */
int   wubu_os_taint_review(WuBuOSTaintLog *log, const WuBuOSTaintEffect *effect);

/*
 * Gate one effect.  On ALLOW, the hash-chained pre-effect record is already
 * durable in the log before this function returns.  Tainted unreviewed
 * effects, missing pre-logs and broken chains all return a negative code with
 * decision == WUBU_OS_TAINT_DECISION_DENY.
 */
int   wubu_os_taint_gate(WuBuOSTaintLog *log, const WuBuOSTaintEffect *effect,
                         WuBuOSTaintGateResult *out);

/* Verify the chain and emit deterministic wizard-training replay evidence. */
int   wubu_os_taint_log_replay(const char *log_path,
                               WuBuOSTaintReplayReport *out);
int   wubu_os_taint_log_verify(const char *log_path,
                               WuBuOSTaintReplayReport *out);

void  wubu_os_taint_stats(const WuBuOSTaintLog *log, WuBuOSTaintStats *out);
const char *wubu_os_taint_decision_name(WuBuOSTaintDecision decision);

#ifdef __cplusplus
}
#endif
#endif /* WUBU_OS_TAINT_LOG_H */

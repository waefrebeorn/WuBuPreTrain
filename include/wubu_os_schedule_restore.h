/*
 * wubu_os_schedule_restore.h -- Verified scheduled-task restore for WuBuOS resume.
 *
 * A resumed session must not blindly reactivate schedules that were persisted
 * by an earlier session.  This module provides the narrow restore primitive:
 *
 *   1. Integrity.  A schedule record is a canonical binary snapshot whose
 *      payload carries a CRC32C and whose header+payload carries an
 *      HMAC-SHA256 under a host-held trust key.  A record that is structurally
 *      valid but unsigned (forged) or edited after signing (tampered) is
 *      rejected before any task is parsed.
 *   2. Fresh approval.  Even a verified record stores schedule definitions
 *      only.  Reactivating a task requires a fresh per-resume approval bound
 *      to the caller-supplied session nonce.  Tasks that are not approved in
 *      the current resume session stay inactive.
 *   3. Trace.  Every restore attempt and per-task decision can be rendered as
 *      deterministic JSONL so wizard training can consume the restore
 *      decisions later.
 *
 * Every bound and key is supplied through WuBuOSScheduleRestoreCfg; nothing
 * is compiled into the module.  No approval state is trusted from the record
 * itself.
 */
#ifndef WUBU_OS_SCHEDULE_RESTORE_H
#define WUBU_OS_SCHEDULE_RESTORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_SCHEDULE_RESTORE_MAX_TASKS    64u
#define WUBU_OS_SCHEDULE_RESTORE_NAME_MAX     64u
#define WUBU_OS_SCHEDULE_RESTORE_KEY_BYTES    32u
#define WUBU_OS_SCHEDULE_RESTORE_DIGEST_BYTES 32u

/* Canonical record: 8-byte magic, 4 u32 header fields, payload, 32-byte MAC. */
#define WUBU_OS_SCHEDULE_RESTORE_ENTRY_OVERHEAD 32u
#define WUBU_OS_SCHEDULE_RESTORE_RECORD_MAX \
    (24u + WUBU_OS_SCHEDULE_RESTORE_MAX_TASKS * \
               (WUBU_OS_SCHEDULE_RESTORE_ENTRY_OVERHEAD + WUBU_OS_SCHEDULE_RESTORE_NAME_MAX) + 32u)

/* Restore-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_SCHEDULE_RESTORE_EINVAL  (-20)
#define WUBU_OS_SCHEDULE_RESTORE_EFORMAT (-21)
#define WUBU_OS_SCHEDULE_RESTORE_ECRC    (-22)
#define WUBU_OS_SCHEDULE_RESTORE_EMAC    (-23)
#define WUBU_OS_SCHEDULE_RESTORE_EBOUND  (-24)
#define WUBU_OS_SCHEDULE_RESTORE_ENONCE  (-25)

typedef enum {
    WUBU_OS_SCHEDULE_DECISION_PENDING  = 0,
    WUBU_OS_SCHEDULE_DECISION_APPROVED = 1,
    WUBU_OS_SCHEDULE_DECISION_REJECTED = 2
} WuBuOSScheduleDecision;

/* A caller-owned schedule definition.  No approval state lives here. */
typedef struct {
    uint32_t id;
    uint32_t flags;
    uint64_t interval_ms;                    /* 0 marks a one-shot task */
    uint64_t due_ms;                         /* caller-supplied due tick */
    char     name[WUBU_OS_SCHEDULE_RESTORE_NAME_MAX];
} WuBuOSScheduleSpec;

/* Fresh per-resume approval callback.  Invoked once per verified task. */
typedef bool (*WuBuOSScheduleApprover)(void *ctx,
                                       const WuBuOSScheduleSpec *spec,
                                       uint64_t session_nonce);

typedef struct {
    uint8_t  trust_key[WUBU_OS_SCHEDULE_RESTORE_KEY_BYTES];
    bool     has_trust_key;
    uint32_t max_tasks;                      /* <= structural max */
    size_t   max_name_bytes;                 /* <= NAME_MAX - 1 */
} WuBuOSScheduleRestoreCfg;

typedef struct {
    WuBuOSScheduleSpec spec;
    WuBuOSScheduleDecision decision;
    bool     active;                         /* only true after fresh approval */
    uint64_t approval_nonce;                 /* nonce that authorised approval */
    uint32_t decision_seq;                   /* 1-based per-task ask order */
} WuBuOSRestoredTask;

typedef struct {
    bool     record_verified;
    bool     record_rejected;
    uint8_t  record_digest[WUBU_OS_SCHEDULE_RESTORE_DIGEST_BYTES];
    uint64_t session_nonce;
    uint32_t task_count;
    uint32_t approved_count;
    uint32_t rejected_count;
    uint32_t pending_count;
    uint32_t active_count;
} WuBuOSScheduleRestoreReport;

typedef struct {
    uint64_t resumes;
    uint64_t verified;
    uint64_t rejected_format;
    uint64_t rejected_tampered;
    uint64_t rejected_forged;
    uint64_t tasks_unapproved_inactive;
} WuBuOSScheduleRestoreStats;

typedef struct {
    WuBuOSScheduleRestoreCfg cfg;
    WuBuOSRestoredTask tasks[WUBU_OS_SCHEDULE_RESTORE_MAX_TASKS];
    uint32_t task_count;
    uint8_t  record_digest[WUBU_OS_SCHEDULE_RESTORE_DIGEST_BYTES];
    uint64_t session_nonce;
    bool     restored;
    bool     record_verified;
    bool     record_rejected;
    WuBuOSScheduleRestoreStats stats;
} WuBuOSScheduleRestore;

void wubu_os_schedule_restore_default_config(WuBuOSScheduleRestoreCfg *cfg);
int  wubu_os_schedule_restore_init(WuBuOSScheduleRestore *restore,
                                   const WuBuOSScheduleRestoreCfg *cfg);

/* Canonical record encoding used to write a schedule snapshot. */
size_t wubu_os_schedule_restore_record_size(const WuBuOSScheduleSpec *tasks,
                                            uint32_t task_count);
int wubu_os_schedule_restore_encode(const WuBuOSScheduleRestoreCfg *cfg,
                                    const WuBuOSScheduleSpec *tasks,
                                    uint32_t task_count,
                                    uint8_t *out, size_t out_cap,
                                    size_t *out_len);

/*
 * Verify the record, then ask the approver again for each verified task.
 * Returns 0 when the record verified (whether or not tasks were approved),
 * or a negative restore-layer code when the record was rejected.  On any
 * failure no task is left active, including tasks from an earlier resume.
 */
int wubu_os_schedule_restore_resume(WuBuOSScheduleRestore *restore,
                                    const uint8_t *record, size_t record_len,
                                    WuBuOSScheduleApprover approver,
                                    void *approver_ctx,
                                    uint64_t session_nonce,
                                    WuBuOSScheduleRestoreReport *report);

bool wubu_os_schedule_restore_task_active(const WuBuOSScheduleRestore *restore,
                                          uint32_t task_id);

/* Deterministic JSONL trace of the last restore attempt and its decisions. */
size_t wubu_os_schedule_restore_trace_write(const WuBuOSScheduleRestore *restore,
                                            char *buf, size_t cap,
                                            size_t *out_len);
int wubu_os_schedule_restore_trace_write_file(const WuBuOSScheduleRestore *restore,
                                              const char *path);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_SCHEDULE_RESTORE_H */
/*
 * wubu_os_truncate.h -- Harness-mediated file-truncation policy for WuBuOS.
 *
 * Truncation (truncate(2), ftruncate(2) or open(2) with O_TRUNC) is mediated
 * by the harness: a task may truncate a file only when the path stays inside
 * that task's own allowed view AND the file is owned by the task. A path
 * outside the view, a file owned by another task, and a symlink that resolves
 * outside the view all fail closed. Every decision is recorded in a
 * deterministic chained trace usable later as a wizard-training signal.
 *
 * The module deliberately does NOT reimplement unlink, rename, mkdir or
 * create-mode policy; those belong to the filesystem-journal lane.
 */
#ifndef WUBU_OS_TRUNCATE_H
#define WUBU_OS_TRUNCATE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_TRUNCATE_PATH_MAX 1024u
#define WUBU_OS_TRUNCATE_TASK_MAX 64u

/* Engine-layer status codes (negative, disjoint from kernel errno codes). */
#define WUBU_OS_TRUNCATE_OK       0
#define WUBU_OS_TRUNCATE_EINVAL   (-1)
#define WUBU_OS_TRUNCATE_EDENIED  (-2)
#define WUBU_OS_TRUNCATE_EBOUND   (-3)
#define WUBU_OS_TRUNCATE_EIO      (-4)
#define WUBU_OS_TRUNCATE_EJOURNAL (-5)

/* ==========================================================================
 * Configuration (caller owned, no hardcoded policy limits)
 * ========================================================================== */

typedef struct {
    uint32_t max_views;        /* retained (task, allowed view root) pairs  */
    uint32_t max_files;        /* retained owned-file registry entries      */
    uint32_t trace_capacity;   /* retained decision-trace records           */
    char     journal_path[WUBU_OS_TRUNCATE_PATH_MAX]; /* optional NDJSON    */
    bool     journal_enabled;  /* persist decision trace to disk            */
    bool     sync_on_write;    /* fsync each decision record                */
    bool     reject_hardlinks; /* fail closed when st_nlink > 1             */
} WuBuOSTruncateCfg;

/* ==========================================================================
 * Decision records and stats
 * ========================================================================== */

typedef enum {
    WUBU_OS_TRUNCATE_VERDICT_DENY  = 0,
    WUBU_OS_TRUNCATE_VERDICT_ALLOW = 1
} WuBuOSTruncateVerdict;

typedef enum {
    WUBU_OS_TRUNCATE_REASON_ALLOWED        = 0,
    WUBU_OS_TRUNCATE_REASON_UNKNOWN_TASK   = 1,
    WUBU_OS_TRUNCATE_REASON_OUTSIDE_VIEW   = 2,
    WUBU_OS_TRUNCATE_REASON_CROSS_TASK     = 3,
    WUBU_OS_TRUNCATE_REASON_SYMLINK_ESCAPE = 4,
    WUBU_OS_TRUNCATE_REASON_UNOWNED        = 5,
    WUBU_OS_TRUNCATE_REASON_INVALID        = 6,
    WUBU_OS_TRUNCATE_REASON_NOT_REGULAR    = 7,
    WUBU_OS_TRUNCATE_REASON_IO_ERROR       = 8,
    WUBU_OS_TRUNCATE_REASON_HARDLINK       = 9
} WuBuOSTruncateReason;

typedef struct {
    uint64_t seq;                    /* monotonic decision sequence        */
    char     task[WUBU_OS_TRUNCATE_TASK_MAX]; /* requesting task id       */
    char     path[WUBU_OS_TRUNCATE_PATH_MAX]; /* requested path           */
    uint64_t requested_size;         /* requested new length in bytes      */
    int64_t  prior_size;             /* length observed before truncation  */
    uint8_t  verdict;                /* WuBuOSTruncateVerdict              */
    uint8_t  reason;                 /* WuBuOSTruncateReason               */
} WuBuOSTruncateDecision;

typedef struct {
    uint64_t checks;
    uint64_t allowed;
    uint64_t denied;
    uint64_t outside_view_attempts;
    uint64_t outside_truncate_accept_count;
    uint64_t cross_task_attempts;
    uint64_t cross_task_truncate_accept_count;
    uint64_t symlink_escape_attempts;
    uint64_t symlink_escape_truncate_accept_count;
    uint64_t unknown_task_denied;
    uint64_t unowned_denied;
    uint64_t invalid_requests;
    uint64_t journal_records;
    uint64_t journal_dropped;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSTruncateStats;

/* ==========================================================================
 * Mediator state
 * ========================================================================== */

typedef struct {
    char task[WUBU_OS_TRUNCATE_TASK_MAX];
    char view_root[WUBU_OS_TRUNCATE_PATH_MAX]; /* realpath-canonicalized */
} WuBuOSTruncateView;

typedef struct {
    char path[WUBU_OS_TRUNCATE_PATH_MAX];      /* realpath-canonicalized */
    char owner[WUBU_OS_TRUNCATE_TASK_MAX];
    uint64_t dev;                              /* inode identity (authoritative) */
    uint64_t ino;
} WuBuOSTruncateOwner;

typedef struct {
    WuBuOSTruncateCfg cfg;
    WuBuOSTruncateView *views;
    uint32_t view_count;
    WuBuOSTruncateOwner *owners;
    uint32_t owner_count;
    WuBuOSTruncateDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t seq;
    uint64_t chain_digest;
    int      journal_fd;
    WuBuOSTruncateStats stats;
    bool     ready;
} WuBuOSTruncateMediator;

/* ==========================================================================
 * Lifecycle, policy registration and mediation
 * ========================================================================== */

void wubu_os_truncate_default_cfg(WuBuOSTruncateCfg *cfg);
int  wubu_os_truncate_validate_cfg(const WuBuOSTruncateCfg *cfg);

int  wubu_os_truncate_init(WuBuOSTruncateMediator *m,
                           const WuBuOSTruncateCfg *cfg);
void wubu_os_truncate_destroy(WuBuOSTruncateMediator *m);

/* Register an allowed view root for a task. The root is canonicalized. */
int  wubu_os_truncate_add_view(WuBuOSTruncateMediator *m, const char *task_id,
                               const char *view_root);

/* Claim ownership of an existing file for a task. Ownership is exclusive. */
int  wubu_os_truncate_claim_file(WuBuOSTruncateMediator *m, const char *task_id,
                                 const char *path);

/* Evaluate the truncation policy and, only when allowed, perform the
 * truncation. Every request produces a deterministic trace decision. */
int  wubu_os_truncate_apply(WuBuOSTruncateMediator *m, const char *task_id,
                            const char *path, uint64_t new_size,
                            WuBuOSTruncateDecision *out);

const WuBuOSTruncateDecision *
     wubu_os_truncate_trace_get(const WuBuOSTruncateMediator *m,
                                uint32_t index);
uint32_t wubu_os_truncate_trace_count(const WuBuOSTruncateMediator *m);
uint64_t wubu_os_truncate_trace_digest(const WuBuOSTruncateMediator *m);
void wubu_os_truncate_stats(const WuBuOSTruncateMediator *m,
                            WuBuOSTruncateStats *out);

const char *wubu_os_truncate_reason_name(uint8_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_TRUNCATE_H */

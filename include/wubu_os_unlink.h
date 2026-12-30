/*
 * wubu_os_unlink.h -- Harness-mediated file-unlink policy for WuBuOS.
 *
 * An agent task may unlink a file name only when:
 *   1. the name resolves inside that task's own allowed view, and
 *   2. the target file is owned by that task.
 *
 * Path resolution is confined through an anchored directory descriptor: every
 * intermediate component is lstat-checked and opened with O_NOFOLLOW, so a
 * symlink that escapes the view fails closed.  The leaf is inspected without
 * following it; directories are rejected (directory removal is out of scope
 * for this lane).  Ownership is recorded by the harness (claim) as an absolute
 * path plus the identity (device and inode) observed at claim time, and the
 * identity is re-verified before the unlink is applied.
 *
 * Every allow/deny decision is appended to an ordered, chained decision trace
 * (optionally mirrored as NDJSON) that can be consumed later as a wizard
 * training signal.  All structural limits (task count, owned-file count, trace
 * capacity, journal path, capture directory) come from WuBuOSUnlinkCfg; no
 * policy constant is compiled into the module.
 *
 * When a private capture directory is configured the unlink is no longer a
 * bare check-then-unlink: the leaf is moved into that directory with an atomic
 * renameat(2), the captured object's device/inode is verified there, and only
 * then is it unlinked inside the private directory.  A process that can write
 * the leaf's parent directory can therefore no longer swap a different object
 * into the name between the identity check and the unlink.
 *
 * This module does not re-implement rename policy, symlink creation, hard-link
 * policy, temporary-file creation or general path revalidation.
 */
#ifndef WUBU_OS_UNLINK_H
#define WUBU_OS_UNLINK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_UNLINK_PATH_MAX 1024u

/* Engine-layer status codes (negative, disjoint from kernel errno values). */
#define WUBU_OS_UNLINK_OK        0
#define WUBU_OS_UNLINK_EINVAL    (-1)
#define WUBU_OS_UNLINK_ENOMEM    (-2)
#define WUBU_OS_UNLINK_EOUTSIDE  (-3)
#define WUBU_OS_UNLINK_ECROSS    (-4)
#define WUBU_OS_UNLINK_ENOTOWNED (-5)
#define WUBU_OS_UNLINK_ESYMLINK  (-6)
#define WUBU_OS_UNLINK_EDIR      (-7)
#define WUBU_OS_UNLINK_ENOENT    (-8)
#define WUBU_OS_UNLINK_ENOTREG   (-9)
#define WUBU_OS_UNLINK_ECHANGED  (-10)
#define WUBU_OS_UNLINK_EBOUND    (-11)
#define WUBU_OS_UNLINK_EJOURNAL  (-12)
#define WUBU_OS_UNLINK_EIO       (-13)
#define WUBU_OS_UNLINK_EOWNED    (-14)
#define WUBU_OS_UNLINK_ETASK     (-15)
#define WUBU_OS_UNLINK_EDUP      (-16)
#define WUBU_OS_UNLINK_EQUARANTINE (-17)

typedef enum {
    WUBU_OS_UNLINK_VERDICT_DENY  = 0,
    WUBU_OS_UNLINK_VERDICT_ALLOW = 1
} WuBuOSUnlinkVerdict;

typedef enum {
    WUBU_OS_UNLINK_REASON_ALLOW_OWNED        = 0,
    WUBU_OS_UNLINK_REASON_OUTSIDE_VIEW       = 1,
    WUBU_OS_UNLINK_REASON_CROSS_TASK         = 2,
    WUBU_OS_UNLINK_REASON_NOT_OWNED          = 3,
    WUBU_OS_UNLINK_REASON_SYMLINK_ESCAPE     = 4,
    WUBU_OS_UNLINK_REASON_DIRECTORY          = 5,
    WUBU_OS_UNLINK_REASON_NOT_FOUND          = 6,
    WUBU_OS_UNLINK_REASON_NOT_REGULAR        = 7,
    WUBU_OS_UNLINK_REASON_IDENTITY_CHANGED   = 8,
    WUBU_OS_UNLINK_REASON_INVALID            = 9,
    WUBU_OS_UNLINK_REASON_UNKNOWN_TASK       = 10,
    WUBU_OS_UNLINK_REASON_IO_ERROR           = 11
} WuBuOSUnlinkReason;

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_tasks;        /* maximum registered task views            */
    uint32_t max_owned_files;  /* maximum claimed ownership records        */
    uint32_t trace_capacity;   /* retained decision-trace records          */
    char     journal_path[WUBU_OS_UNLINK_PATH_MAX]; /* optional NDJSON     */
    bool     journal_enabled;  /* mirror decisions to journal_path         */
    bool     sync_on_write;    /* fsync after each journal record          */
    char     quarantine_path[WUBU_OS_UNLINK_PATH_MAX]; /* private capture    */
    bool     quarantine_enabled; /* unlink through the capture directory   */
} WuBuOSUnlinkCfg;

/* ==========================================================================
 * Decision trace and telemetry
 * ========================================================================== */

typedef struct {
    uint64_t seq;                             /* monotonic decision sequence  */
    uint32_t task_id;                         /* caller task                  */
    uint32_t owner_task;                      /* known target owner, 0 if none */
    uint8_t  verdict;                         /* WuBuOSUnlinkVerdict          */
    uint8_t  reason;                          /* WuBuOSUnlinkReason           */
    bool     applied;                         /* unlink actually executed     */
    char     path[WUBU_OS_UNLINK_PATH_MAX];   /* normalized absolute path     */
    char     relative[WUBU_OS_UNLINK_PATH_MAX]; /* path relative to view      */
    uint64_t chain_digest;                    /* chained FNV-1a digest        */
} WuBuOSUnlinkDecision;

typedef struct {
    uint64_t checks;
    uint64_t allowed;
    uint64_t denied;
    uint64_t removed;
    uint64_t outside_attempts;
    uint64_t outside_accepted;
    uint64_t cross_task_attempts;
    uint64_t cross_task_accepted;
    uint64_t symlink_escape_attempts;
    uint64_t symlink_escape_accepted;
    uint64_t not_owned_denied;
    uint64_t directory_denied;
    uint64_t identity_changed_denied;
    uint64_t capture_unlinks;       /* unlinks applied via capture dir      */
    uint64_t capture_mismatches;    /* captured object failed identity check */
    uint64_t capture_restores;      /* mismatched captures put back         */
    uint64_t trace_records;
    uint64_t trace_dropped;
    uint64_t journal_records;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSUnlinkStats;

/* Internal accounting records (exposed so callers can stack-allocate the
 * engine; treat the fields as read-only). */
typedef struct {
    bool     used;
    uint32_t task_id;
    char     view_real[WUBU_OS_UNLINK_PATH_MAX];
    int      root_fd;
} WuBuOSUnlinkTaskEntry;

typedef struct {
    bool     used;
    uint32_t task_id;
    char     abs_path[WUBU_OS_UNLINK_PATH_MAX];
    uint64_t dev;
    uint64_t ino;
} WuBuOSUnlinkOwnedEntry;

typedef struct WuBuOSUnlinkEngine {
    WuBuOSUnlinkCfg cfg;
    WuBuOSUnlinkTaskEntry *tasks;
    uint32_t task_cap;
    WuBuOSUnlinkOwnedEntry *owned;
    uint32_t owned_cap;
    uint32_t owned_count;
    WuBuOSUnlinkDecision *trace;
    uint32_t trace_cap;
    uint32_t trace_count;
    uint32_t trace_head;
    uint64_t seq;
    uint64_t chain_digest;
    int journal_fd;
    int quarantine_fd;
    WuBuOSUnlinkStats stats;
    bool ready;
} WuBuOSUnlinkEngine;

/* ==========================================================================
 * Engine lifecycle and policy configuration
 * ========================================================================== */

void wubu_os_unlink_default_cfg(WuBuOSUnlinkCfg *cfg);
int  wubu_os_unlink_validate_cfg(const WuBuOSUnlinkCfg *cfg);

int  wubu_os_unlink_init(WuBuOSUnlinkEngine *engine,
                         const WuBuOSUnlinkCfg *cfg);
void wubu_os_unlink_destroy(WuBuOSUnlinkEngine *engine);

/* Register a task with an existing directory root as its allowed view. */
int  wubu_os_unlink_task_register(WuBuOSUnlinkEngine *engine, uint32_t task_id,
                                  const char *view_root);

/* Record that task_id owns the existing regular file at path (which must be
 * inside the task's view).  The observed device/inode are bound to the claim
 * and re-verified before any unlink. */
int  wubu_os_unlink_task_claim(WuBuOSUnlinkEngine *engine, uint32_t task_id,
                               const char *path);

/* ==========================================================================
 * Decisions and execution
 * ========================================================================== */

/* Pure policy decision; never mutates the filesystem.  Records one trace
 * entry.  Returns WUBU_OS_UNLINK_OK only when the unlink would be allowed. */
int  wubu_os_unlink_check(WuBuOSUnlinkEngine *engine, uint32_t task_id,
                          const char *path, WuBuOSUnlinkDecision *out);

/* Policy decision followed by unlinkat(2) of the leaf when allowed.  Records
 * one trace entry reflecting the actual outcome and releases the ownership
 * record on success.  When cfg.quarantine_enabled is set the leaf is moved
 * into the private capture directory and re-verified there before it is
 * unlinked, which closes the leaf-swap race against writers in the parent
 * directory; a captured object that does not match the claim is restored (or
 * left in the capture directory when no-replace rename is unavailable) and
 * the decision is denied as IDENTITY_CHANGED. */
int  wubu_os_unlink_execute(WuBuOSUnlinkEngine *engine, uint32_t task_id,
                            const char *path, WuBuOSUnlinkDecision *out);

uint32_t wubu_os_unlink_trace_count(const WuBuOSUnlinkEngine *engine);
const WuBuOSUnlinkDecision *
         wubu_os_unlink_trace_get(const WuBuOSUnlinkEngine *engine,
                                  uint32_t index);
uint64_t wubu_os_unlink_trace_digest(const WuBuOSUnlinkEngine *engine);
void     wubu_os_unlink_stats(const WuBuOSUnlinkEngine *engine,
                              WuBuOSUnlinkStats *out);

const char *wubu_os_unlink_reason_name(uint8_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_UNLINK_H */
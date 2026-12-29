/*
 * wubu_os_hardlink.h -- Harness-mediated hard-link creation policy for WuBuOS.
 *
 * A task may create a hard link only to a regular file inside its own
 * registered allowed view.  Outside targets, directory/special targets,
 * destination escapes and cross-task inode aliases fail closed.  Every
 * allow/deny decision is appended to a deterministic, chained trace (and
 * optionally an NDJSON journal) usable later as a wizard-training signal.
 *
 * This module does not implement the rooted restricted file view, temporary
 * file creation or namespaces.  The harness supplies already-canonical
 * per-task view roots; this policy layer keeps an anchored descriptor for
 * each root, walks every request component by component without following
 * symlinks, and links from a pinned target descriptor into a pinned
 * destination directory so a concurrent path swap cannot redirect the link.
 *
 * Every capacity and journal setting is carried by WuBuOSHardlinkCfg; nothing
 * policy-specific is compiled into the module.
 */
#ifndef WUBU_OS_HARDLINK_H
#define WUBU_OS_HARDLINK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_HARDLINK_PATH_MAX 1024u
#define WUBU_OS_HARDLINK_ID_MAX   64u

/* Policy-layer status codes (negative, disjoint from kernel/agent ranges). */
#define WUBU_OS_HARDLINK_OK         0
#define WUBU_OS_HARDLINK_EINVAL     (-30)
#define WUBU_OS_HARDLINK_EOUTSIDE   (-31)
#define WUBU_OS_HARDLINK_ENOTREG    (-32)
#define WUBU_OS_HARDLINK_ECROSSTASK (-33)
#define WUBU_OS_HARDLINK_EEXIST     (-34)
#define WUBU_OS_HARDLINK_EBOUND     (-35)
#define WUBU_OS_HARDLINK_ENOMEM     (-36)
#define WUBU_OS_HARDLINK_EIO        (-37)
#define WUBU_OS_HARDLINK_EOVERLAP   (-38)
#define WUBU_OS_HARDLINK_ENOVIEW    (-39)
#define WUBU_OS_HARDLINK_EJOURNAL   (-40)
#define WUBU_OS_HARDLINK_EDUP       (-41)

typedef enum {
    WUBU_OS_HARDLINK_VERDICT_DENY  = 0,
    WUBU_OS_HARDLINK_VERDICT_ALLOW = 1
} WuBuOSHardlinkVerdict;

typedef enum {
    WUBU_OS_HARDLINK_REASON_ALLOWED = 0,
    WUBU_OS_HARDLINK_REASON_OUTSIDE_VIEW = 1,
    WUBU_OS_HARDLINK_REASON_LINK_OUTSIDE_VIEW = 2,
    WUBU_OS_HARDLINK_REASON_TARGET_MISSING = 3,
    WUBU_OS_HARDLINK_REASON_NOT_REGULAR = 4,
    WUBU_OS_HARDLINK_REASON_CROSS_TASK = 5,
    WUBU_OS_HARDLINK_REASON_LINK_EXISTS = 6,
    WUBU_OS_HARDLINK_REASON_SAME_INODE = 7,
    WUBU_OS_HARDLINK_REASON_VIEW_UNKNOWN = 8,
    WUBU_OS_HARDLINK_REASON_INVALID = 9,
    WUBU_OS_HARDLINK_REASON_LINK_PARENT_MISSING = 10,
    WUBU_OS_HARDLINK_REASON_ALIAS_BOUND = 11,
    WUBU_OS_HARDLINK_REASON_SYSTEM_ERROR = 12
} WuBuOSHardlinkReason;

/* ==========================================================================
 * Configuration, allowed views and decision records (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_views;        /* maximum registered task views            */
    uint32_t max_inodes;       /* maximum tracked inode ownership records  */
    uint32_t trace_capacity;   /* retained in-memory decision records      */
    bool     journal_enabled;  /* append decisions to journal_path         */
    bool     sync_on_write;    /* fsync after each journal record          */
    char     journal_path[WUBU_OS_HARDLINK_PATH_MAX]; /* optional NDJSON    */
} WuBuOSHardlinkCfg;

typedef struct {
    char task_id[WUBU_OS_HARDLINK_ID_MAX];
    char root[WUBU_OS_HARDLINK_PATH_MAX]; /* canonical allowed view root    */
} WuBuOSHardlinkView;

typedef struct {
    char task_id[WUBU_OS_HARDLINK_ID_MAX];
    char root[WUBU_OS_HARDLINK_PATH_MAX]; /* canonical allowed view root    */
    int  root_fd;                         /* anchored root descriptor       */
} WuBuOSHardlinkRegisteredView;

typedef struct {
    uint64_t dev;
    uint64_t ino;
    char     task_id[WUBU_OS_HARDLINK_ID_MAX];
} WuBuOSHardlinkInodeOwner;

typedef struct {
    uint64_t seq;                 /* monotonic decision sequence          */
    int32_t  rc;                  /* WUBU_OS_HARDLINK_* result            */
    uint8_t  verdict;             /* WuBuOSHardlinkVerdict                */
    uint8_t  reason;              /* WuBuOSHardlinkReason                 */
    uint64_t target_dev;
    uint64_t target_ino;
    uint64_t target_mode;
    uint64_t chain_digest;
    char     task_id[WUBU_OS_HARDLINK_ID_MAX];
    char     target[WUBU_OS_HARDLINK_PATH_MAX];
    char     link[WUBU_OS_HARDLINK_PATH_MAX];
} WuBuOSHardlinkDecision;

typedef struct {
    uint64_t requests;
    uint64_t allowed;
    uint64_t denied;
    uint64_t outside_attempts;
    uint64_t outside_accepted;
    uint64_t outside_link_attempts;
    uint64_t outside_link_accepted;
    uint64_t directory_attempts;
    uint64_t directory_accepted;
    uint64_t symlink_attempts;
    uint64_t symlink_accepted;
    uint64_t cross_task_attempts;
    uint64_t cross_task_accepted;
    uint64_t link_exists_denied;
    uint64_t invalid_requests;
    uint64_t inodes_tracked;
    uint64_t journal_records;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSHardlinkStats;

typedef struct {
    WuBuOSHardlinkCfg cfg;
    WuBuOSHardlinkRegisteredView *views;
    uint32_t view_count;
    WuBuOSHardlinkInodeOwner *inodes;
    uint32_t inode_count;
    WuBuOSHardlinkDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t seq;
    uint64_t chain_digest;
    int journal_fd;
    WuBuOSHardlinkStats stats;
    bool ready;
} WuBuOSHardlinkEngine;

/* ==========================================================================
 * Lifecycle and policy configuration
 * ========================================================================== */

void wubu_os_hardlink_default_cfg(WuBuOSHardlinkCfg *cfg);
int  wubu_os_hardlink_validate_cfg(const WuBuOSHardlinkCfg *cfg);

int  wubu_os_hardlink_init(WuBuOSHardlinkEngine *engine,
                           const WuBuOSHardlinkCfg *cfg);
void wubu_os_hardlink_destroy(WuBuOSHardlinkEngine *engine);

/* Registers a task's canonical allowed view root.  Duplicate task ids and
 * overlapping roots belonging to different tasks are rejected (fail closed). */
int  wubu_os_hardlink_register_view(WuBuOSHardlinkEngine *engine,
                                    const WuBuOSHardlinkView *view);

/* Mediates one hard-link creation.  On success the link exists and the target
 * inode is attributed to the requesting task.  Every request, allowed or
 * denied, appends one deterministic decision record. */
int  wubu_os_hardlink_create(WuBuOSHardlinkEngine *engine, const char *task_id,
                             const char *target_path, const char *link_path,
                             WuBuOSHardlinkDecision *out);

/* Deterministic decision trace and telemetry. */
const WuBuOSHardlinkDecision *
     wubu_os_hardlink_trace_get(const WuBuOSHardlinkEngine *engine,
                                uint32_t index);
uint32_t wubu_os_hardlink_trace_count(const WuBuOSHardlinkEngine *engine);
uint64_t wubu_os_hardlink_trace_digest(const WuBuOSHardlinkEngine *engine);
void wubu_os_hardlink_stats(const WuBuOSHardlinkEngine *engine,
                            WuBuOSHardlinkStats *out);

const char *wubu_os_hardlink_reason_name(uint8_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_HARDLINK_H */
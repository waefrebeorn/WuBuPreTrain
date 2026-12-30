/*
 * wubu_os_rename.h -- Harness-mediated rename/replace policy for WuBuOS.
 *
 * A task may rename a file only when the source and the destination both stay
 * inside that task's allowed view.  A rename never replaces another task's
 * file, never swaps in a path from outside the view, and fails closed when the
 * destination's identity changes between the policy check and the atomic
 * commit.  Every check and commit decision is recorded in an ordered,
 * chained trace that can be exported as deterministic JSONL for later
 * wizard-training.
 *
 * This layer does not implement symlink policy, hard-link policy, temporary
 * file creation or a second content revalidator: it canonicalises the
 * existing parent with realpath(), then at commit pins both parent
 * directories inside the allowed view with openat2(RESOLVE_BENEATH) from the
 * registered view root, verifies their captured identity, and delegates the
 * namespace mutation to renameat2() on the pinned directory descriptors
 * (RENAME_NOREPLACE / RENAME_EXCHANGE), refusing anything it cannot make
 * atomic.  An ancestor swap between the policy check and the commit therefore
 * cannot redirect the rename outside the view.  Every capacity is supplied by
 * WuBuOSRenameCfg; nothing about a task, view, owner or trace bound is
 * compiled into the module.
 */
#ifndef WUBU_OS_RENAME_H
#define WUBU_OS_RENAME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_RENAME_PATH_MAX     1024u
#define WUBU_OS_RENAME_TASK_MAX     64u
#define WUBU_OS_RENAME_DETAIL_MAX   192u

/* Rename-layer status codes (negative, disjoint from sibling wubuos lanes). */
#define WUBU_OS_RENAME_OK        0
#define WUBU_OS_RENAME_EINVAL    (-30)
#define WUBU_OS_RENAME_EBOUND    (-31)
#define WUBU_OS_RENAME_EVIEW     (-32)
#define WUBU_OS_RENAME_EFOREIGN  (-33)
#define WUBU_OS_RENAME_EIDENTITY (-34)
#define WUBU_OS_RENAME_EEXIST    (-35)
#define WUBU_OS_RENAME_ENOENT    (-36)
#define WUBU_OS_RENAME_ESYMLINK  (-37)
#define WUBU_OS_RENAME_ETICKET   (-38)
#define WUBU_OS_RENAME_ETAMPER   (-39)
#define WUBU_OS_RENAME_EJOURNAL  (-40)
#define WUBU_OS_RENAME_ENOSYS    (-41)
#define WUBU_OS_RENAME_EIO       (-42)

/* Request flag: permit replacing a destination that the caller already owns. */
#define WUBU_OS_RENAME_F_REPLACE (1u << 0)

/* ==========================================================================
 * Configuration and caller-owned request types
 * ========================================================================== */

typedef struct {
    uint32_t max_roots;        /* total allowed-view roots across all tasks  */
    uint32_t max_owners;       /* total registered path owners               */
    uint32_t trace_capacity;   /* retained decision records                  */
    bool     journal_enabled;  /* persist decision trace to disk             */
    bool     sync_on_write;    /* fsync each journal record and parent dir   */
    char     journal_path[WUBU_OS_RENAME_PATH_MAX]; /* optional NDJSON file */
} WuBuOSRenameCfg;

typedef struct {
    char     task_id[WUBU_OS_RENAME_TASK_MAX];
    char     src[WUBU_OS_RENAME_PATH_MAX];
    char     dst[WUBU_OS_RENAME_PATH_MAX];
    uint32_t flags;            /* WUBU_OS_RENAME_F_*                         */
} WuBuOSRenameRequest;

/* Inode identity captured by the check phase and re-verified at commit. */
typedef struct {
    bool     present;
    uint64_t dev;
    uint64_t ino;
    uint32_t mode;
    uint64_t size;
    uint64_t mtime_ns;
    uint64_t ctime_ns;
} WuBuOSRenameIdentity;

typedef enum {
    WUBU_OS_RENAME_VERDICT_DENY  = 0,
    WUBU_OS_RENAME_VERDICT_ALLOW = 1
} WuBuOSRenameVerdict;

typedef enum {
    WUBU_OS_RENAME_REASON_ALLOW_NEW             = 0,
    WUBU_OS_RENAME_REASON_ALLOW_REPLACE_OWN     = 1,
    WUBU_OS_RENAME_REASON_VIEW_ESCAPE_SOURCE    = 2,
    WUBU_OS_RENAME_REASON_VIEW_ESCAPE_DEST      = 3,
    WUBU_OS_RENAME_REASON_FOREIGN_SOURCE_OWNER  = 4,
    WUBU_OS_RENAME_REASON_FOREIGN_DEST_OWNER    = 5,
    WUBU_OS_RENAME_REASON_UNOWNED_SOURCE        = 6,
    WUBU_OS_RENAME_REASON_UNOWNED_DEST          = 7,
    WUBU_OS_RENAME_REASON_DEST_EXISTS           = 8,
    WUBU_OS_RENAME_REASON_IDENTITY_CHANGED      = 9,
    WUBU_OS_RENAME_REASON_DEST_APPEARED         = 10,
    WUBU_OS_RENAME_REASON_DEST_MISSING          = 11,
    WUBU_OS_RENAME_REASON_SOURCE_MISSING        = 12,
    WUBU_OS_RENAME_REASON_SOURCE_CHANGED        = 13,
    WUBU_OS_RENAME_REASON_SYMLINK               = 14,
    WUBU_OS_RENAME_REASON_INVALID               = 15,
    WUBU_OS_RENAME_REASON_VIEW_UNKNOWN          = 16,
    WUBU_OS_RENAME_REASON_ATOMIC_UNSUPPORTED    = 17
} WuBuOSRenameReason;

typedef enum {
    WUBU_OS_RENAME_STAGE_CHECK  = 0,
    WUBU_OS_RENAME_STAGE_COMMIT = 1
} WuBuOSRenameStage;

typedef struct {
    uint64_t seq;                 /* monotonic decision sequence             */
    uint32_t stage;               /* WuBuOSRenameStage                       */
    uint32_t verdict;             /* WuBuOSRenameVerdict                     */
    uint32_t reason;              /* WuBuOSRenameReason                      */
    bool     dst_present;         /* destination existed at check time       */
    bool     replaced;            /* destination replaced (own file)         */
    char     task_id[WUBU_OS_RENAME_TASK_MAX];
    char     src[WUBU_OS_RENAME_PATH_MAX];
    char     dst[WUBU_OS_RENAME_PATH_MAX];
    uint64_t chain;               /* FNV-1a chain digest after this record   */
} WuBuOSRenameDecision;

/*
 * A check-phase ticket binds the canonical paths and destination identity so
 * the commit phase can detect a changed destination (or a forged ticket)
 * before and during the atomic namespace operation.
 */
typedef struct {
    bool     valid;
    uint64_t token;
    uint64_t check_seq;
    uint64_t check_chain;
    bool     replace_requested;
    char     task_id[WUBU_OS_RENAME_TASK_MAX];
    char     src[WUBU_OS_RENAME_PATH_MAX];
    char     dst[WUBU_OS_RENAME_PATH_MAX];
    WuBuOSRenameIdentity src_identity;
    WuBuOSRenameIdentity dst_identity;
    WuBuOSRenameIdentity src_parent_identity;
    WuBuOSRenameIdentity dst_parent_identity;
} WuBuOSRenameTicket;

typedef struct {
    uint64_t checks;
    uint64_t commits;
    uint64_t allowed;
    uint64_t denied;
    uint64_t own_replaces;
    uint64_t escaping_rename_attempts;
    uint64_t escaping_rename_accept_count;
    uint64_t foreign_replace_attempts;
    uint64_t foreign_replace_accept_count;
    uint64_t replaced_destination_attempts;
    uint64_t replaced_destination_accept_count;
    uint64_t trace_records;
    uint64_t trace_dropped;
    uint64_t journal_write_failures;
    uint64_t view_recheck_denies;
    uint64_t path_pin_successes;
    uint64_t path_pin_failures;
    uint64_t chain_digest;
} WuBuOSRenameStats;

typedef struct {
    char     task_id[WUBU_OS_RENAME_TASK_MAX];
    char     root[WUBU_OS_RENAME_PATH_MAX]; /* canonical allowed-view root   */
    uint64_t dev;                           /* root identity for commit pin  */
    uint64_t ino;
} WuBuOSRenameRoot;

typedef struct {
    char     task_id[WUBU_OS_RENAME_TASK_MAX];
    char     path[WUBU_OS_RENAME_PATH_MAX]; /* canonical owned path          */
    uint64_t dev;
    uint64_t ino;
    uint64_t registered_seq;
} WuBuOSRenameOwner;

typedef struct {
    WuBuOSRenameCfg cfg;
    WuBuOSRenameRoot *roots;
    uint32_t root_count;
    uint32_t root_capacity;
    WuBuOSRenameOwner *owners;
    uint32_t owner_count;
    uint32_t owner_capacity;
    WuBuOSRenameDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t seq;
    uint64_t chain_digest;
    uint64_t ticket_seq;
    int      journal_fd;
    WuBuOSRenameStats stats;
    bool     ready;
} WuBuOSRenameEngine;

/* ==========================================================================
 * Config, lifecycle, views and ownership
 * ========================================================================== */

void wubu_os_rename_default_cfg(WuBuOSRenameCfg *cfg);
int  wubu_os_rename_validate_cfg(const WuBuOSRenameCfg *cfg);

int  wubu_os_rename_init(WuBuOSRenameEngine *engine,
                         const WuBuOSRenameCfg *cfg);
void wubu_os_rename_destroy(WuBuOSRenameEngine *engine);

/* Add an allowed-view root for a task.  The root must exist, must not be "/"
 * and is canonicalised with realpath(). */
int  wubu_os_rename_add_view(WuBuOSRenameEngine *engine,
                             const char *task_id, const char *root);

/* Register a task as the owner of a path inside its allowed view.  The path
 * is canonicalised (parent realpath + leaf) and an existing symlink leaf is
 * rejected.  Re-registering the same task updates the identity; a foreign
 * owner is rejected. */
int  wubu_os_rename_register_owner(WuBuOSRenameEngine *engine,
                                   const char *task_id, const char *path);

/* ==========================================================================
 * Check / commit mediation
 * ========================================================================== */

/*
 * Phase 1: fail-closed policy check.  Both canonical paths must be inside the
 * caller's allowed view.  The source must be a task-owned regular file.  An
 * existing destination must be owned by the caller (and the replace flag must
 * be set); an unowned or foreign destination is denied.  The destination's
 * current inode identity is captured in the ticket.
 */
int  wubu_os_rename_check(WuBuOSRenameEngine *engine,
                          const WuBuOSRenameRequest *request,
                          WuBuOSRenameTicket *out_ticket,
                          WuBuOSRenameDecision *out_decision);

/*
 * Phase 2: atomic commit.  Re-verifies the ticket, re-checks that both
 * canonical paths still lie inside the caller's allowed view, pins both
 * parent directories with openat2(RESOLVE_BENEATH) from the registered view
 * root and confirms their captured identity, then:
 *   - destination absent at check -> renameat2(RENAME_NOREPLACE) on the
 *     pinned directory descriptors; a created destination fails closed with
 *     EEXIST;
 *   - destination owned by the caller -> renameat2(RENAME_EXCHANGE) on the
 *     pinned directory descriptors, then an atomic identity comparison of
 *     the displaced entry; a mismatch is swapped back and denied.
 * An ancestor swap between check and commit therefore cannot redirect the
 * rename outside the allowed view.
 */
int  wubu_os_rename_commit(WuBuOSRenameEngine *engine,
                           WuBuOSRenameTicket *ticket,
                           WuBuOSRenameDecision *out_decision);

/* Convenience one-shot check + commit. */
int  wubu_os_rename_apply(WuBuOSRenameEngine *engine,
                          const WuBuOSRenameRequest *request,
                          WuBuOSRenameDecision *out_decision);

/* ==========================================================================
 * Trace, stats and contract self-check
 * ========================================================================== */

const WuBuOSRenameDecision *
     wubu_os_rename_trace_get(const WuBuOSRenameEngine *engine,
                              uint32_t index);
uint32_t wubu_os_rename_trace_count(const WuBuOSRenameEngine *engine);
uint64_t wubu_os_rename_trace_digest(const WuBuOSRenameEngine *engine);
void wubu_os_rename_stats(const WuBuOSRenameEngine *engine,
                          WuBuOSRenameStats *out);

/* Deterministic NDJSON export of the retained decision trace. */
int  wubu_os_rename_trace_export_jsonl(const WuBuOSRenameEngine *engine,
                                       const char *path);

int  wubu_os_rename_status_json(FILE *f, const WuBuOSRenameEngine *engine);

const char *wubu_os_rename_reason_name(uint32_t reason);
const char *wubu_os_rename_stage_name(uint32_t stage);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_RENAME_H */

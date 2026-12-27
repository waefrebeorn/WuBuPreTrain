/*
 * wubu_os_temp_create.h -- Exclusive temporary-file creation for WuBuOS.
 *
 * The harness creates agent temporary files itself instead of trusting a
 * model-generated pathname:
 *
 *   - every creation uses O_CREAT | O_EXCL | O_NOFOLLOW relative to an
 *     already-open directory descriptor, so a pre-existing path or a symlink
 *     planted at the temporary name fails closed and is never followed;
 *   - each accepted file is bound to the creating task (task id + device/inode
 *     identity) and a later open by another task is refused;
 *   - every allow/deny decision, with its sequence number and deny reason, is
 *     retained in an ordered decision trace (and optional NDJSON journal) that
 *     can be replayed into wizard-training signals.
 *
 * This module deliberately does NOT re-implement path revalidation, a rooted
 * restricted file view, namespaces, or the filesystem journal: it owns only
 * the create/open decision and leaves those layers to their own modules.
 *
 * All names, bounds, permission bits, seed and journal settings come from
 * WuBuOSTempCfg; nothing is compiled into the module.
 */
#ifndef WUBU_OS_TEMP_CREATE_H
#define WUBU_OS_TEMP_CREATE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_TEMP_PATH_MAX       1024u
#define WUBU_OS_TEMP_NAME_MAX       256u
#define WUBU_OS_TEMP_TASK_MAX       128u

/* Engine-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_TEMP_OK           0
#define WUBU_OS_TEMP_EINVAL     (-1)
#define WUBU_OS_TEMP_ENOMEM     (-2)
#define WUBU_OS_TEMP_EPREEXIST  (-3)
#define WUBU_OS_TEMP_ESYMLINK   (-4)
#define WUBU_OS_TEMP_EDENIED    (-5)
#define WUBU_OS_TEMP_EBOUND     (-6)
#define WUBU_OS_TEMP_EIO        (-7)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    char     root_dir[WUBU_OS_TEMP_PATH_MAX];  /* existing directory for temps */
    char     name_prefix[WUBU_OS_TEMP_NAME_MAX]; /* auto-name prefix             */
    uint32_t file_mode;        /* creation permission bits (e.g. 0600)      */
    uint32_t max_files;        /* bound on tasks' live temp records         */
    uint32_t max_name_attempts;/* bound on auto-name collision retries      */
    uint32_t trace_capacity;   /* retained decision-trace records           */
    uint64_t seed;             /* deterministic auto-name seed              */
    char     journal_path[WUBU_OS_TEMP_PATH_MAX]; /* optional NDJSON trace    */
    bool     journal_enabled;  /* persist decision trace to disk            */
    bool     sync_on_write;    /* fsync each journal record                 */
} WuBuOSTempCfg;

/* ==========================================================================
 * Decisions, ownership records and statistics
 * ========================================================================== */

typedef enum {
    WUBU_OS_TEMP_OP_CREATE = 0,
    WUBU_OS_TEMP_OP_OPEN   = 1
} WuBuOSTempOp;

typedef enum {
    WUBU_OS_TEMP_VERDICT_DENY  = 0,
    WUBU_OS_TEMP_VERDICT_ALLOW = 1
} WuBuOSTempVerdict;

typedef enum {
    WUBU_OS_TEMP_REASON_CREATED    = 0, /* exclusive create accepted        */
    WUBU_OS_TEMP_REASON_OPENED     = 1, /* same-task re-open accepted       */
    WUBU_OS_TEMP_REASON_PREEXISTING= 2, /* name already exists              */
    WUBU_OS_TEMP_REASON_SYMLINK    = 3, /* symlink planted at the name      */
    WUBU_OS_TEMP_REASON_CROSS_TASK = 4, /* owner does not match opener      */
    WUBU_OS_TEMP_REASON_UNKNOWN    = 5, /* name is not a tracked temp file  */
    WUBU_OS_TEMP_REASON_REPLACED   = 6, /* name now resolves to another file*/
    WUBU_OS_TEMP_REASON_INVALID    = 7, /* bad task id / name / state       */
    WUBU_OS_TEMP_REASON_BOUND      = 8, /* record or attempt bound exceeded */
    WUBU_OS_TEMP_REASON_IO         = 9  /* unexpected syscall failure       */
} WuBuOSTempReason;

typedef struct {
    uint64_t seq;                 /* monotonic decision sequence          */
    uint32_t op;                  /* WuBuOSTempOp                         */
    uint8_t  verdict;             /* WuBuOSTempVerdict                    */
    uint8_t  reason;              /* WuBuOSTempReason                     */
    int32_t  sys_errno;           /* errno from the refused syscall       */
    uint32_t attempts;            /* auto-name attempts used (1 otherwise)*/
    char     task_id[WUBU_OS_TEMP_TASK_MAX];
    char     name[WUBU_OS_TEMP_NAME_MAX];
    uint64_t dev;                 /* bound identity, 0 unless accepted    */
    uint64_t ino;
} WuBuOSTempDecision;

typedef struct {
    char     name[WUBU_OS_TEMP_NAME_MAX];
    char     task_id[WUBU_OS_TEMP_TASK_MAX];
    uint64_t dev;
    uint64_t ino;
} WuBuOSTempRecord;

typedef struct {
    uint64_t create_attempts;
    uint64_t created;
    uint64_t open_attempts;
    uint64_t opened;
    uint64_t denied;
    uint64_t preexisting_rejected;
    uint64_t symlink_rejected;
    uint64_t cross_task_rejected;
    uint64_t unknown_rejected;
    uint64_t replaced_rejected;
    uint64_t invalid_rejected;
    uint64_t bound_rejected;
    uint64_t active_files;
    uint64_t trace_records;
    uint64_t journal_records;
    uint64_t trace_dropped;
    uint64_t journal_write_failures;
    uint64_t trace_digest;
} WuBuOSTempStats;

typedef struct {
    WuBuOSTempCfg cfg;
    int      dir_fd;
    WuBuOSTempRecord *records;
    uint32_t record_count;
    uint32_t record_cap;
    WuBuOSTempDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t trace_digest;
    uint64_t seq;
    uint64_t auto_ordinal;
    int      journal_fd;
    WuBuOSTempStats stats;
    bool     ready;
} WuBuOSTempCreator;

/* ==========================================================================
 * Lifecycle
 * ========================================================================== */

void wubu_os_temp_default_cfg(WuBuOSTempCfg *cfg);
int  wubu_os_temp_validate_cfg(const WuBuOSTempCfg *cfg);
int  wubu_os_temp_init(WuBuOSTempCreator *creator, const WuBuOSTempCfg *cfg);
void wubu_os_temp_destroy(WuBuOSTempCreator *creator);

/* ==========================================================================
 * Exclusive creation and bound open
 * ========================================================================== */

/* Create `name` (a single path component under root_dir) exclusively for
 * `task_id`.  Any pre-existing path or symlink at `name` fails closed and the
 * new file is bound to the creating task.  On success *out_fd is an owned
 * O_CLOEXEC descriptor and *out_decision (optional) is the allow record. */
int  wubu_os_temp_create(WuBuOSTempCreator *creator, const char *task_id,
                         const char *name, int *out_fd,
                         WuBuOSTempDecision *out_decision);

/* Deterministically generate a fresh name from (seed, task_id, ordinal) and
 * create it.  Colliding names are skipped (each skip recorded as a denial)
 * up to cfg.max_name_attempts; a pre-existing path is never accepted. */
int  wubu_os_temp_create_auto(WuBuOSTempCreator *creator, const char *task_id,
                              char *out_name, size_t out_cap, int *out_fd,
                              WuBuOSTempDecision *out_decision);

/* Open a live temp file created by the same task.  A different task, unknown
 * name, replaced inode, or symlink at the name fails closed. */
int  wubu_os_temp_open(WuBuOSTempCreator *creator, const char *task_id,
                       const char *name, int *out_fd,
                       WuBuOSTempDecision *out_decision);

/* Preview the deterministic auto-name for an ordinal without creating it. */
int  wubu_os_temp_name_preview(const WuBuOSTempCreator *creator,
                               const char *task_id, uint64_t ordinal,
                               char *out, size_t cap);

/* Returns WUBU_OS_TEMP_OK only when `task_id` owns `name`. */
int  wubu_os_temp_bind_check(const WuBuOSTempCreator *creator,
                             const char *task_id, const char *name);

/* ==========================================================================
 * Decision trace / stats
 * ========================================================================== */

const WuBuOSTempDecision *wubu_os_temp_trace_get(const WuBuOSTempCreator *creator,
                                                 uint32_t index);
uint32_t wubu_os_temp_trace_count(const WuBuOSTempCreator *creator);
uint64_t wubu_os_temp_trace_digest(const WuBuOSTempCreator *creator);
void     wubu_os_temp_stats(const WuBuOSTempCreator *creator,
                            WuBuOSTempStats *out);

const char *wubu_os_temp_reason_name(uint8_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_TEMP_CREATE_H */
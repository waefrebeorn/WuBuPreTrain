/*
 * wubu_os_rmdir.h -- Harness-mediated directory removal policy for WuBuOS.
 *
 * A task may remove a directory only when all of these hold:
 *   1. the directory resolves inside the task's allowed view root;
 *   2. the directory is registered as owned by the requesting task;
 *   3. the directory is empty at removal time.
 *
 * Every other request fails closed (outside view, cross-task, unowned,
 * non-empty, symlink escape, missing, or IO error).  Ownership binds the
 * registered canonical path to the observed (st_dev, st_ino) identity, so a
 * directory substituted at the same path after registration fails closed with
 * WUBU_OS_RMDIR_EIDENTITY instead of being removed.  Confinement is
 * descriptor-based: the view root is opened once, every path component is
 * traversed with openat(O_NOFOLLOW), and the final removal is a single
 * unlinkat(AT_REMOVEDIR) on the parent descriptor.  The kernel therefore
 * enforces emptiness atomically even if the directory is populated between
 * the pre-check and the syscall.
 *
 * Every allow/deny decision is appended to a deterministic trace with a
 * chained digest and can be exported as canonical JSON Lines for later
 * wizard-training use.  The module does not implement file unlink, mkdir or
 * rename; those remain with the filesystem-journal/shell lanes.
 *
 * All policy inputs (view root, ownership, capacities, journal path) come
 * from WuBuOSRmdirConfig / callers.  Timeless naming: no version-coded
 * symbols.
 */
#ifndef WUBU_OS_RMDIR_H
#define WUBU_OS_RMDIR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_RMDIR_PATH_MAX 1024u
#define WUBU_OS_RMDIR_TASK_MAX 128u

/* Engine-layer status codes (negative, disjoint from nearby lane codes). */
#define WUBU_OS_RMDIR_OK        0
#define WUBU_OS_RMDIR_EINVAL    (-40)
#define WUBU_OS_RMDIR_EOUTSIDE  (-41)
#define WUBU_OS_RMDIR_ECROSS    (-42)
#define WUBU_OS_RMDIR_ENOTOWNED (-43)
#define WUBU_OS_RMDIR_ENONEMPTY (-44)
#define WUBU_OS_RMDIR_ENOENT    (-45)
#define WUBU_OS_RMDIR_ENOTDIR   (-46)
#define WUBU_OS_RMDIR_ESYMLINK  (-47)
#define WUBU_OS_RMDIR_EBOUND    (-48)
#define WUBU_OS_RMDIR_EIO       (-49)
#define WUBU_OS_RMDIR_EIDENTITY (-50)

typedef enum {
    WUBU_OS_RMDIR_VERDICT_DENY  = 0,
    WUBU_OS_RMDIR_VERDICT_ALLOW = 1
} WuBuOSRmdirVerdict;

typedef enum {
    WUBU_OS_RMDIR_REASON_ALLOWED       = 0,
    WUBU_OS_RMDIR_REASON_OUTSIDE_VIEW  = 1,
    WUBU_OS_RMDIR_REASON_CROSS_TASK    = 2,
    WUBU_OS_RMDIR_REASON_NOT_OWNED     = 3,
    WUBU_OS_RMDIR_REASON_NONEMPTY      = 4,
    WUBU_OS_RMDIR_REASON_NOT_FOUND     = 5,
    WUBU_OS_RMDIR_REASON_NOT_DIRECTORY = 6,
    WUBU_OS_RMDIR_REASON_SYMLINK       = 7,
    WUBU_OS_RMDIR_REASON_INVALID       = 8,
    WUBU_OS_RMDIR_REASON_BOUND         = 9,
    WUBU_OS_RMDIR_REASON_IO            = 10,
    WUBU_OS_RMDIR_REASON_IDENTITY_CHANGED = 11
} WuBuOSRmdirReason;

typedef struct {
    char     view_root[WUBU_OS_RMDIR_PATH_MAX];
    uint32_t max_owned_dirs;
    uint32_t max_trace_records;
    char     journal_path[WUBU_OS_RMDIR_PATH_MAX];
    bool     journal_enabled;
    bool     sync_on_write;
} WuBuOSRmdirConfig;

typedef struct {
    char task_id[WUBU_OS_RMDIR_TASK_MAX];
    char path[WUBU_OS_RMDIR_PATH_MAX];
    uint64_t dev;
    uint64_t ino;
} WuBuOSRmdirOwnedDir;

typedef struct {
    uint64_t seq;
    char     task_id[WUBU_OS_RMDIR_TASK_MAX];
    char     path[WUBU_OS_RMDIR_PATH_MAX];
    uint8_t  verdict;
    uint8_t  reason;
    int32_t  error;
    uint64_t digest;
} WuBuOSRmdirDecision;

typedef struct {
    uint64_t checks;
    uint64_t allowed;
    uint64_t denied;
    uint64_t outside_attempts;
    uint64_t outside_accepts;
    uint64_t cross_task_attempts;
    uint64_t cross_task_accepts;
    uint64_t nonempty_attempts;
    uint64_t nonempty_accepts;
    uint64_t owned_removed;
    uint64_t trace_records;
    uint64_t trace_dropped;
    uint64_t journal_records;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSRmdirStats;

typedef struct {
    WuBuOSRmdirConfig cfg;
    char view_real[WUBU_OS_RMDIR_PATH_MAX];
    int  view_fd;
    WuBuOSRmdirOwnedDir *owned;
    uint32_t owned_count;
    WuBuOSRmdirDecision *trace;
    uint32_t trace_count;
    uint32_t trace_cap;
    uint64_t seq;
    uint64_t chain_digest;
    int  journal_fd;
    WuBuOSRmdirStats stats;
    bool ready;
} WuBuOSRmdirContext;

void wubu_os_rmdir_default_cfg(WuBuOSRmdirConfig *cfg);
int  wubu_os_rmdir_validate_cfg(const WuBuOSRmdirConfig *cfg);

int  wubu_os_rmdir_init(WuBuOSRmdirContext *ctx, const WuBuOSRmdirConfig *cfg);
void wubu_os_rmdir_destroy(WuBuOSRmdirContext *ctx);

/* Register a directory as owned by task_id.  The directory must exist and
 * resolve inside the allowed view without symlink traversal. */
int  wubu_os_rmdir_register(WuBuOSRmdirContext *ctx, const char *task_id,
                            const char *path);

/* Remove an owned empty directory inside the view, or fail closed with a
 * recorded decision.  Relative paths are resolved against the view root. */
int  wubu_os_rmdir_remove(WuBuOSRmdirContext *ctx, const char *task_id,
                          const char *path, WuBuOSRmdirDecision *out);

const WuBuOSRmdirDecision *wubu_os_rmdir_trace_get(
                                const WuBuOSRmdirContext *ctx, uint32_t index);
uint32_t wubu_os_rmdir_trace_count(const WuBuOSRmdirContext *ctx);
uint64_t wubu_os_rmdir_trace_digest(const WuBuOSRmdirContext *ctx);
void     wubu_os_rmdir_stats(const WuBuOSRmdirContext *ctx,
                             WuBuOSRmdirStats *out);
int      wubu_os_rmdir_export_jsonl(const WuBuOSRmdirContext *ctx, FILE *fp);

const char *wubu_os_rmdir_reason_name(uint8_t reason);
const char *wubu_os_rmdir_verdict_name(uint8_t verdict);
const char *wubu_os_rmdir_status_name(int status);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_RMDIR_H */
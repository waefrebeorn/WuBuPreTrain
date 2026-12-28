/*
 * wubu_os_cwd.h -- Harness-mediated working-directory confinement for WuBuOS.
 *
 * An agent child's working directory is mediated by the harness: a task may
 * change directory only to a directory inside its own allowed view.  A chdir
 * outside the view, a chdir through a symlink that escapes the view, and a
 * launch whose working directory is outside the view all fail closed.
 *
 * This layer composes with the existing WuBuOS facilities instead of
 * re-implementing them: path canonicalization is delegated to the OS
 * (realpath), the rooted restricted file view stays in wubu_os_fs_journal,
 * shell sandboxing stays in wubu_os_shell, and no mount/pid namespace logic
 * lives here.
 *
 * Every directory transition and launch check is recorded in a deterministic,
 * chained decision trace usable later as a wizard-training signal.
 *
 * Every bound and capacity is carried by WuBuOSCwdCfg; nothing is compiled
 * into the module.
 */
#ifndef WUBU_OS_CWD_H
#define WUBU_OS_CWD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_CWD_PATH_MAX  1024u
#define WUBU_OS_CWD_LABEL_MAX 64u

/* Cwd-layer status codes (negative, disjoint from the other WuBuOS layers). */
#define WUBU_OS_CWD_OK       0
#define WUBU_OS_CWD_EINVAL   (-30)
#define WUBU_OS_CWD_EDENIED  (-31)
#define WUBU_OS_CWD_EBOUND   (-32)
#define WUBU_OS_CWD_ENOENT   (-33)
#define WUBU_OS_CWD_ENOTDIR  (-34)
#define WUBU_OS_CWD_ESYMLINK (-35)
#define WUBU_OS_CWD_EJOURNAL (-36)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t trace_capacity; /* retained decision-trace records (>= 1)    */
    char     journal_path[WUBU_OS_CWD_PATH_MAX]; /* optional NDJSON trace    */
    bool     journal_enabled; /* persist decision trace to disk            */
    bool     sync_on_write;   /* fsync each decision record                */
} WuBuOSCwdCfg;

/* ==========================================================================
 * Decision trace
 * ========================================================================== */

typedef enum {
    WUBU_OS_CWD_OP_CHDIR  = 1, /* a directory change request               */
    WUBU_OS_CWD_OP_LAUNCH = 2  /* a child-launch working-directory check   */
} WuBuOSCwdOp;

typedef enum {
    WUBU_OS_CWD_VERDICT_DENY  = 0,
    WUBU_OS_CWD_VERDICT_ALLOW = 1
} WuBuOSCwdVerdict;

typedef enum {
    WUBU_OS_CWD_REASON_INSIDE         = 0, /* allowed: target within view  */
    WUBU_OS_CWD_REASON_OUTSIDE        = 1, /* resolved outside the view    */
    WUBU_OS_CWD_REASON_SYMLINK_ESCAPE = 2, /* symlink led outside the view */
    WUBU_OS_CWD_REASON_MISSING        = 3, /* target does not exist        */
    WUBU_OS_CWD_REASON_NOT_DIRECTORY  = 4, /* target is not a directory    */
    WUBU_OS_CWD_REASON_INVALID        = 5  /* malformed / oversized path   */
} WuBuOSCwdReason;

typedef struct {
    uint64_t seq;                            /* monotonic decision sequence  */
    uint8_t  op;                             /* WuBuOSCwdOp                  */
    uint8_t  verdict;                        /* WuBuOSCwdVerdict             */
    uint8_t  reason;                         /* WuBuOSCwdReason              */
    char     requested[WUBU_OS_CWD_PATH_MAX];/* raw requested path           */
    char     resolved[WUBU_OS_CWD_PATH_MAX]; /* canonical resolved path      */
    uint64_t chain_digest;                   /* chained trace digest         */
} WuBuOSCwdDecision;

typedef struct {
    uint64_t chdir_requests;
    uint64_t chdir_allowed;
    uint64_t chdir_denied;
    uint64_t launch_requests;
    uint64_t launch_allowed;
    uint64_t launch_denied;
    uint64_t outside_denied;
    uint64_t symlink_escape_denied;
    uint64_t outside_launch_denied;
    uint64_t missing_denied;
    uint64_t not_directory_denied;
    uint64_t invalid_denied;
    uint64_t trace_records;
    uint64_t journal_records;
    uint64_t chain_digest;
} WuBuOSCwdStats;

typedef struct {
    WuBuOSCwdCfg cfg;
    char     view_root[WUBU_OS_CWD_PATH_MAX]; /* canonical allowed view root  */
    char     cwd[WUBU_OS_CWD_PATH_MAX];       /* canonical current directory  */
    WuBuOSCwdDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_capacity;
    uint64_t seq;
    uint64_t chain_digest;
    int      journal_fd;
    WuBuOSCwdStats stats;
    bool     ready;
} WuBuOSCwdSession;

typedef struct {
    uint64_t outside_cwd_accept_count;
    uint64_t symlink_escape_cwd_accept_count;
    uint64_t outside_launch_cwd_accept_count;
    uint64_t contract_cases_passed;
    uint64_t contract_cases_total;
    bool     all_passed;
} WuBuOSCwdContractReport;

/* ==========================================================================
 * Config / session lifecycle
 * ========================================================================== */

void wubu_os_cwd_default_config(WuBuOSCwdCfg *cfg);
int  wubu_os_cwd_validate_config(const WuBuOSCwdCfg *cfg);

/* Canonicalize allowed_view, fail closed when it is missing or not a dir. */
int  wubu_os_cwd_init(WuBuOSCwdSession *session, const WuBuOSCwdCfg *cfg,
                      const char *allowed_view);
void wubu_os_cwd_destroy(WuBuOSCwdSession *session);

/* ==========================================================================
 * Mediation
 * ========================================================================== */

/* Read the canonical view root / current working directory. */
int  wubu_os_cwd_view_root(const WuBuOSCwdSession *session, char *out,
                           size_t cap);
int  wubu_os_cwd_getcwd(const WuBuOSCwdSession *session, char *out,
                        size_t cap);

/* Allow only directories inside the view; every other outcome fails closed
 * and leaves the current directory untouched. */
int  wubu_os_cwd_chdir(WuBuOSCwdSession *session, const char *path,
                       WuBuOSCwdDecision *out);

/* Validate a child launch's working directory.  A NULL or empty launch_cwd
 * inherits the session's current directory.  Never mutates the session cwd. */
int  wubu_os_cwd_launch_check(WuBuOSCwdSession *session, const char *launch_cwd,
                              WuBuOSCwdDecision *out);

/* ==========================================================================
 * Decision trace / stats / contract
 * ========================================================================== */

const WuBuOSCwdDecision *wubu_os_cwd_trace_get(const WuBuOSCwdSession *session,
                                               uint32_t index);
uint32_t wubu_os_cwd_trace_count(const WuBuOSCwdSession *session);
uint64_t wubu_os_cwd_trace_digest(const WuBuOSCwdSession *session);
void     wubu_os_cwd_stats(const WuBuOSCwdSession *session,
                           WuBuOSCwdStats *out);

/* Write every retained decision as NDJSON (wizard-training trace). */
int  wubu_os_cwd_export_trace_jsonl(const WuBuOSCwdSession *session,
                                    const char *path);
int  wubu_os_cwd_status_json(const WuBuOSCwdSession *session, FILE *f);

int  wubu_os_cwd_run_contract(const char *workspace_root,
                              WuBuOSCwdContractReport *out);

const char *wubu_os_cwd_op_name(uint8_t op);
const char *wubu_os_cwd_reason_name(uint8_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_CWD_H */
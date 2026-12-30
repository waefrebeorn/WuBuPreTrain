/*
 * wubu_os_fd_inherit.h -- Descriptor-inheritance control for WuBuOS launches.
 *
 * A child process launched through this module starts with only the file
 * descriptors the launching task explicitly places in its pass list.  Every
 * other open descriptor -- including descriptors opened by another task in
 * the same process -- is closed before execve().  If a forbidden descriptor
 * cannot be closed, or a pass-list entry names a descriptor the launching
 * task does not own, the launch fails closed and no child is executed.
 *
 * Every planning, close and verification decision is written to an ordered,
 * chained decision trace (optionally mirrored to an NDJSON journal) that can
 * be consumed later as a wizard-training signal.
 *
 * This module deliberately does NOT implement a per-task descriptor cap,
 * environment sanitization, process mediation or namespaces: callers compose
 * it with those layers.  All bounds live in WuBuOSFdInheritCfg.
 */
#ifndef WUBU_OS_FD_INHERIT_H
#define WUBU_OS_FD_INHERIT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_FD_INHERIT_PATH_MAX 512u
#define WUBU_OS_FD_INHERIT_NAME_MAX 64u

/* Engine-layer status codes (negative, disjoint from other WuBuOS lanes). */
#define WUBU_OS_FD_INHERIT_OK         0
#define WUBU_OS_FD_INHERIT_EINVAL   (-30)
#define WUBU_OS_FD_INHERIT_EDENIED  (-31)
#define WUBU_OS_FD_INHERIT_ELEAK    (-32)
#define WUBU_OS_FD_INHERIT_EBOUND   (-33)
#define WUBU_OS_FD_INHERIT_EMISSING (-34)
#define WUBU_OS_FD_INHERIT_EDUP     (-35)
#define WUBU_OS_FD_INHERIT_EJOURNAL (-36)
#define WUBU_OS_FD_INHERIT_ECHILD   (-37)
#define WUBU_OS_FD_INHERIT_ESYS     (-38)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_pass_fds;    /* upper bound on explicit pass-list entries   */
    uint32_t trace_capacity;  /* retained decision-trace records             */
    uint32_t max_scan_fds;    /* bound on the runtime descriptor-table scan  */
    uint32_t task_id;         /* the task compiling and launching the child  */
    char     journal_path[WUBU_OS_FD_INHERIT_PATH_MAX]; /* optional NDJSON   */
    bool     journal_enabled; /* persist the decision trace to disk          */
    bool     sync_on_write;   /* fsync each journal record                   */
    /* Optional deterministic syscall hooks (NULL => real syscalls).  A probe
     * returns 1 when the descriptor is open, 0 when closed, <0 on error; a
     * close hook returns 0 on success and <0 on error. */
    int  (*close_hook)(int fd, void *ctx);
    int  (*probe_hook)(int fd, void *ctx);
    void *hook_ctx;
} WuBuOSFdInheritCfg;

typedef struct {
    int      fd;                                  /* descriptor number    */
    uint32_t owner_task;                          /* task that opened it  */
    char     label[WUBU_OS_FD_INHERIT_NAME_MAX];  /* human/trace label    */
} WuBuOSFdPassEntry;

typedef struct {
    int      fd;
    uint32_t owner_task;                          /* task that opened it  */
} WuBuOSFdOpenEntry;

typedef struct {
    uint32_t task_id;                             /* launching task       */
    const WuBuOSFdPassEntry *pass;                /* explicit pass list   */
    uint32_t pass_count;
    const WuBuOSFdOpenEntry *open;                /* optional inventory   */
    uint32_t open_count;
} WuBuOSFdInheritSpec;

typedef enum {
    WUBU_OS_FD_ACTION_CLOSE = 0,
    WUBU_OS_FD_ACTION_ALLOW = 1,
    WUBU_OS_FD_ACTION_DENY  = 2
} WuBuOSFdInheritAction;

typedef enum {
    WUBU_OS_FD_INHERIT_REASON_PASSED       = 0,
    WUBU_OS_FD_INHERIT_REASON_UNLISTED     = 1,
    WUBU_OS_FD_INHERIT_REASON_CROSS_TASK   = 2,
    WUBU_OS_FD_INHERIT_REASON_CLOSE_FAILED = 3,
    WUBU_OS_FD_INHERIT_REASON_LEAK         = 4,
    WUBU_OS_FD_INHERIT_REASON_INVALID      = 5
} WuBuOSFdInheritReason;

typedef enum {
    WUBU_OS_FD_STAGE_PLAN    = 0,
    WUBU_OS_FD_STAGE_ENFORCE = 1,
    WUBU_OS_FD_STAGE_VERIFY  = 2,
    WUBU_OS_FD_STAGE_SPAWN   = 3
} WuBuOSFdInheritStage;

typedef struct {
    uint32_t fd;
    uint32_t owner_task;
    uint8_t  action;    /* WuBuOSFdInheritAction */
    uint8_t  reason;    /* WuBuOSFdInheritReason */
} WuBuOSFdInheritDecision;

typedef struct {
    uint32_t task_id;
    uint32_t pass_count;
    uint32_t allowed_count;
    uint32_t close_count;
    uint32_t inventory_count;
    WuBuOSFdPassEntry *pass;                 /* owned, sorted by fd */
    WuBuOSFdInheritDecision *decisions;      /* owned, sorted by fd */
    uint32_t decision_count;
    uint64_t digest;
    bool     compiled;
} WuBuOSFdInheritPlan;

typedef struct {
    uint64_t seq;
    uint32_t fd;
    uint32_t owner_task;
    uint8_t  stage;    /* WuBuOSFdInheritStage */
    uint8_t  action;   /* WuBuOSFdInheritAction */
    uint8_t  reason;   /* WuBuOSFdInheritReason */
    uint8_t  reserved;
} WuBuOSFdInheritTrace;

typedef struct {
    uint64_t checks;
    uint64_t allowed;
    uint64_t closed;
    uint64_t denied;
    uint64_t cross_task_attempts;
    uint64_t cross_task_accepted;
    uint64_t forbidden_attempts;
    uint64_t forbidden_accepted;
    uint64_t leak_detected;
    uint64_t fail_closed;
    uint64_t close_failures;
    uint64_t spawns;
    uint64_t journal_records;
    uint64_t journal_dropped;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSFdInheritStats;

typedef struct {
    WuBuOSFdInheritCfg cfg;
    WuBuOSFdInheritTrace *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t seq;
    uint64_t chain_digest;
    int      journal_fd;
    WuBuOSFdInheritStats stats;
    bool     ready;
} WuBuOSFdInheritEngine;

void wubu_os_fd_inherit_default_cfg(WuBuOSFdInheritCfg *cfg);
int  wubu_os_fd_inherit_validate_cfg(const WuBuOSFdInheritCfg *cfg);

int  wubu_os_fd_inherit_engine_init(WuBuOSFdInheritEngine *engine,
                                    const WuBuOSFdInheritCfg *cfg);
void wubu_os_fd_inherit_engine_destroy(WuBuOSFdInheritEngine *engine);

int  wubu_os_fd_inherit_plan_compile(WuBuOSFdInheritEngine *engine,
                                     const WuBuOSFdInheritSpec *spec,
                                     WuBuOSFdInheritPlan *out);
void wubu_os_fd_inherit_plan_free(WuBuOSFdInheritPlan *plan);
bool wubu_os_fd_inherit_plan_allows(const WuBuOSFdInheritPlan *plan, int fd);

/* Close every descriptor the inventory plan marks forbidden, clear
 * FD_CLOEXEC on the explicitly passed descriptors, and verify that no
 * forbidden descriptor remains open.  Any remaining forbidden descriptor is
 * an ELEAK fail-closed result: the caller must not exec. */
int  wubu_os_fd_inherit_enforce_inventory(WuBuOSFdInheritEngine *engine,
                                          const WuBuOSFdInheritPlan *plan);
int  wubu_os_fd_inherit_enforce_process(WuBuOSFdInheritEngine *engine,
                                        const WuBuOSFdInheritPlan *plan);

/* Fork, enforce the plan in the child, and execve(path, argv, envp).  The
 * child starts with only the pass-list descriptors; the launch fails closed
 * with ELEAK when any forbidden descriptor would remain open.
 *
 * spawn() is asynchronous: on success it returns OK as soon as execve() has
 * closed the CLOEXEC status channel and does NOT wait for the child to exit.
 * The caller owns *out_pid and must reap it; *out_status is 0.  On a
 * fail-closed error the aborted child is reaped before returning, *out_pid is
 * the reaped pid and *out_status holds its wait status. */
int  wubu_os_fd_inherit_spawn(WuBuOSFdInheritEngine *engine,
                              const WuBuOSFdInheritPlan *plan,
                              const char *path, char *const argv[],
                              char *const envp[], pid_t *out_pid,
                              int *out_status);

const WuBuOSFdInheritTrace *wubu_os_fd_inherit_trace_get(
    const WuBuOSFdInheritEngine *engine, uint32_t index);
uint32_t wubu_os_fd_inherit_trace_count(const WuBuOSFdInheritEngine *engine);
uint64_t wubu_os_fd_inherit_trace_digest(const WuBuOSFdInheritEngine *engine);
void wubu_os_fd_inherit_stats(const WuBuOSFdInheritEngine *engine,
                              WuBuOSFdInheritStats *out);

const char *wubu_os_fd_inherit_action_name(uint8_t action);
const char *wubu_os_fd_inherit_reason_name(uint8_t reason);
const char *wubu_os_fd_inherit_stage_name(uint8_t stage);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_FD_INHERIT_H */

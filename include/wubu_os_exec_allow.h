/*
 * wubu_os_exec_allow.h -- Executable launch confinement for WuBuOS agents.
 *
 * An agent child may exec only an executable that is:
 *
 *   1. inside its allowed view (an anchored directory descriptor opened once
 *      at init), and
 *   2. on an explicit caller-supplied allow list.
 *
 * Paths are normalized and walked one component at a time from the anchored
 * root descriptor with AT_SYMLINK_NOFOLLOW / O_NOFOLLOW, so ".." traversal,
 * absolute paths outside the view, prefix-confusable siblings, and symlinks
 * that escape the view all fail closed.  Symlinks are rejected outright
 * (stricter than containment), matching the fail-closed design of the rooted
 * restricted view.
 *
 * A "#!" script is only authorized when its interpreter path is itself inside
 * the anchored view, resolves to a non-script regular executable, and is on
 * the explicit allow list; otherwise the launch is denied EINTERP.  Otherwise
 * allowing one script would silently allow an arbitrary out-of-view
 * interpreter (for example /bin/sh) to be executed by the kernel.
 *
 * Every allowed/denied decision is recorded as a deterministic hash-chained
 * training trace.  The launch helper authorizes the exact open file descriptor
 * and executes it with fexecve() so the kernel does not re-resolve a path that
 * could have changed after the check.
 *
 * Nothing here re-implements cwd confinement, the umask ceiling, path
 * revalidation, namespaces, or the rooted restricted file view: this module
 * only decides whether a requested executable may launch and binds the
 * decision to an inode.
 *
 * All structural limits live in WuBuOSExecAllowCfg; nothing is compiled in.
 */
#ifndef WUBU_OS_EXEC_ALLOW_H
#define WUBU_OS_EXEC_ALLOW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_EXEC_ALLOW_PATH_MAX   1024u
#define WUBU_OS_EXEC_ALLOW_REASON_MAX 32u

/* Status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_EXEC_ALLOW_OK             0
#define WUBU_OS_EXEC_ALLOW_EINVAL        (-1)
#define WUBU_OS_EXEC_ALLOW_ETRAVERSAL    (-2)
#define WUBU_OS_EXEC_ALLOW_EOUTSIDE      (-3)
#define WUBU_OS_EXEC_ALLOW_ESYMLINK      (-4)
#define WUBU_OS_EXEC_ALLOW_ENOTFOUND     (-5)
#define WUBU_OS_EXEC_ALLOW_ENOTDIR       (-6)
#define WUBU_OS_EXEC_ALLOW_ENOTREG       (-7)
#define WUBU_OS_EXEC_ALLOW_ENOTEXEC      (-8)
#define WUBU_OS_EXEC_ALLOW_ENOTALLOWED   (-9)
#define WUBU_OS_EXEC_ALLOW_EIO          (-10)
#define WUBU_OS_EXEC_ALLOW_EBUDGET      (-11)
#define WUBU_OS_EXEC_ALLOW_ECONFIG      (-12)
#define WUBU_OS_EXEC_ALLOW_EACCES       (-13)
#define WUBU_OS_EXEC_ALLOW_EFULL        (-14)
#define WUBU_OS_EXEC_ALLOW_EEXEC        (-15)
#define WUBU_OS_EXEC_ALLOW_ENOMEM       (-16)
#define WUBU_OS_EXEC_ALLOW_EINTERP      (-17)

typedef struct {
    char     root[WUBU_OS_EXEC_ALLOW_PATH_MAX]; /* allowed view root         */
    uint32_t max_path_bytes;                    /* normalized path cap       */
    uint32_t max_components;                    /* path component cap        */
    uint32_t max_allow_entries;                 /* allow list capacity       */
    uint32_t trace_capacity;                    /* training trace slots      */
    uint64_t seed;                              /* trace hash-chain seed     */
    bool     allow_absolute_inside_root;        /* accept root-prefixed path */
} WuBuOSExecAllowCfg;

typedef struct {
    uint64_t checks;
    uint64_t allowed;
    uint64_t denied;
    uint64_t denied_traversal;
    uint64_t denied_outside;
    uint64_t denied_symlink;
    uint64_t denied_not_allowed;
    uint64_t denied_not_found;
    uint64_t denied_not_regular;
    uint64_t denied_not_exec;
    uint64_t denied_other;
    uint64_t opened_fds;
    uint64_t spawned;
    uint64_t trace_records;
    uint64_t trace_dropped;
} WuBuOSExecAllowStats;

typedef struct {
    bool     allowed;
    int      status;
    bool     absolute_input;
    bool     allow_matched;
    uint32_t allow_index;
    char     requested[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char     relative[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char     resolved[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char     reason[WUBU_OS_EXEC_ALLOW_REASON_MAX];
} WuBuOSExecAllowDecision;

typedef struct {
    uint64_t seq;
    bool     allowed;
    int      status;
    bool     absolute_input;
    bool     allow_matched;
    uint32_t allow_index;
    uint64_t path_digest;
    uint64_t chain_hash;
    char     requested[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char     relative[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char     resolved[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char     reason[WUBU_OS_EXEC_ALLOW_REASON_MAX];
} WuBuOSExecAllowTrace;

typedef struct {
    char path[WUBU_OS_EXEC_ALLOW_PATH_MAX];
} WuBuOSExecAllowEntry;

typedef struct WuBuOSExecAllow {
    WuBuOSExecAllowCfg    cfg;
    int                   root_fd;
    char                  root_real[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    size_t                root_len;
    WuBuOSExecAllowEntry *allow;
    uint32_t              allow_count;
    uint32_t              allow_cap;
    WuBuOSExecAllowStats  stats;
    WuBuOSExecAllowTrace *traces;
    size_t                trace_count;
    size_t                trace_cap;
    uint64_t              trace_seq;
    uint64_t              chain;
    bool                  ready;
} WuBuOSExecAllow;

void wubu_os_exec_allow_default_config(WuBuOSExecAllowCfg *cfg);
int  wubu_os_exec_allow_validate_config(const WuBuOSExecAllowCfg *cfg);
int  wubu_os_exec_allow_init(WuBuOSExecAllow *exec,
                             const WuBuOSExecAllowCfg *cfg);
void wubu_os_exec_allow_destroy(WuBuOSExecAllow *exec);

/* Add one explicit allow entry.  Relative entries are normalized; absolute
 * entries must be component-boundary descendants of the root.  Duplicates are
 * idempotent and return OK. */
int  wubu_os_exec_allow_add(WuBuOSExecAllow *exec, const char *path);
uint32_t wubu_os_exec_allow_count(const WuBuOSExecAllow *exec);

/* Authorization decision: validates view containment, regular-file and
 * execute-bit requirements, an exact allow-list match, and (for a "#!" script)
 * that the interpreter is an in-view, allow-listed, non-script regular
 * executable.  Records one training trace. */
int  wubu_os_exec_allow_check(WuBuOSExecAllow *exec, const char *requested,
                              WuBuOSExecAllowDecision *out);

/* Same checks plus an O_NOFOLLOW | O_CLOEXEC open of the authorized inode.
 * On success returns OK and writes the fd to *out_fd for fexecve()/execveat();
 * a denied request writes -1.  Records one training trace. */
int  wubu_os_exec_allow_authorize_fd(WuBuOSExecAllow *exec,
                                     const char *requested,
                                     WuBuOSExecAllowDecision *out,
                                     int *out_fd);

/* Authorize, fork, and fexecve() the exact authorized descriptor.  Returns OK
 * only when the child exited 0; denials never fork.  *out_exit_status receives
 * the child exit code (or -signal) when a child was launched. */
int  wubu_os_exec_allow_spawn(WuBuOSExecAllow *exec,
                              const char *requested,
                              char *const argv[],
                              char *const envp[],
                              WuBuOSExecAllowDecision *out,
                              int *out_exit_status);

size_t   wubu_os_exec_allow_trace_count(const WuBuOSExecAllow *exec);
int      wubu_os_exec_allow_trace_get(const WuBuOSExecAllow *exec,
                                      size_t index,
                                      WuBuOSExecAllowTrace *out);
uint64_t wubu_os_exec_allow_trace_seq(const WuBuOSExecAllow *exec);
uint64_t wubu_os_exec_allow_trace_digest(const WuBuOSExecAllow *exec);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_EXEC_ALLOW_H */
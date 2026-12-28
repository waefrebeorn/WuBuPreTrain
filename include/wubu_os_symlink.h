/*
 * wubu_os_symlink.h -- Symlink creation and follow mediation for WuBuOS.
 *
 * The harness mediates every symlink operation an agent task requests:
 *
 *   1. A task may create a symlink only when both the link location and the
 *      fully resolved target stay inside the caller's allowed view.  Escapes
 *      through "..", absolute paths, pre-existing symlink aliases and symlink
 *      chains fail closed before any directory entry is created.
 *   2. Following a symlink owned by another task inside a sticky
 *      world-writable directory fails closed, mirroring the intent of the
 *      Linux fs.protected_symlinks sysctl (a symlink is followed only when it
 *      is outside a sticky world-writable directory, when the symlink and
 *      follower uids match, or when the directory and symlink owners match).
 *      Task ownership is the harness identity; uid checks are a second layer.
 *   3. Every allow/deny decision is appended to a bounded, sequence-numbered
 *      trace with a chained digest, deterministic for identical inputs.  The
 *      trace is usable later as a wizard-training signal.
 *
 * The module does not reimplement hard-link policy, temporary-file creation,
 * path revalidation, or the rooted restricted file view; it is a focused
 * policy and resolution layer that calls POSIX lstat/readlink/symlink only
 * after the policy allows the operation.
 *
 * All bounds (symlink chain depth, trace capacity, owner registry capacity)
 * and the sticky-directory policy switch are carried by
 * WuBuOSSymlinkConfig; none are compiled into the module.
 */
#ifndef WUBU_OS_SYMLINK_H
#define WUBU_OS_SYMLINK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_SYMLINK_PATH_MAX 1024u

/* Engine-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_SYMLINK_OK      0
#define WUBU_OS_SYMLINK_EINVAL  (-30)
#define WUBU_OS_SYMLINK_EDENIED (-31)
#define WUBU_OS_SYMLINK_EBOUND  (-32)
#define WUBU_OS_SYMLINK_ENOENT  (-33)
#define WUBU_OS_SYMLINK_EIO     (-34)
#define WUBU_OS_SYMLINK_EEXIST  (-35)
#define WUBU_OS_SYMLINK_ENOMEM  (-36)

typedef enum {
    WUBU_OS_SYMLINK_OP_CREATE = 1,
    WUBU_OS_SYMLINK_OP_FOLLOW = 2
} WuBuOSSymlinkOp;

typedef enum {
    WUBU_OS_SYMLINK_VERDICT_DENY  = 0,
    WUBU_OS_SYMLINK_VERDICT_ALLOW = 1
} WuBuOSSymlinkVerdict;

typedef enum {
    WUBU_OS_SYMLINK_REASON_OK = 0,
    WUBU_OS_SYMLINK_REASON_ESCAPE = 1,          /* resolved target leaves view */
    WUBU_OS_SYMLINK_REASON_OUTSIDE_VIEW = 2,    /* link location leaves view   */
    WUBU_OS_SYMLINK_REASON_CROSS_TASK_STICKY = 3, /* another task's link       */
    WUBU_OS_SYMLINK_REASON_UID_STICKY = 4,      /* protected_symlinks uid rule */
    WUBU_OS_SYMLINK_REASON_CHAIN_BOUND = 5,     /* symlink chain too deep      */
    WUBU_OS_SYMLINK_REASON_INVALID = 6,         /* malformed request/target    */
    WUBU_OS_SYMLINK_REASON_MISSING = 7,         /* link does not exist         */
    WUBU_OS_SYMLINK_REASON_IO = 8               /* filesystem error            */
} WuBuOSSymlinkReason;

typedef struct {
    uint32_t max_link_hops;        /* symlink chain expansion cap         */
    uint32_t trace_capacity;       /* retained decision-trace records     */
    uint32_t owner_capacity;       /* retained created-link owner records */
    bool     enforce_sticky_protection; /* sticky world-writable follow rule */
} WuBuOSSymlinkConfig;

/* Caller-owned task view: the only subtree the task may touch. */
typedef struct {
    uint32_t task_id;                              /* harness task identity  */
    uint32_t uid;                                  /* task's filesystem uid  */
    char     root[WUBU_OS_SYMLINK_PATH_MAX];       /* canonical view root    */
} WuBuOSSymlinkView;

/* Optional metadata override (NULL means derive from lstat/readlink). */
typedef struct {
    uint32_t owner_task_id;        /* owning task, 0 when unknown             */
    uint32_t owner_uid;            /* symlink owner uid                       */
    uint32_t follower_uid;         /* following task's uid                    */
    uint32_t dir_owner_uid;        /* containing directory owner uid          */
    uint32_t dir_mode;             /* containing directory st_mode            */
} WuBuOSSymlinkMeta;

typedef struct {
    uint64_t seq;                  /* monotonic 1-based decision sequence     */
    uint8_t  op;                   /* WuBuOSSymlinkOp                         */
    uint8_t  verdict;              /* WuBuOSSymlinkVerdict                    */
    uint8_t  reason;               /* WuBuOSSymlinkReason                     */
    uint32_t caller_task;          /* task requesting the operation           */
    uint32_t owner_task;           /* link owner task, 0 when unknown         */
    uint64_t chain_digest;         /* FNV-1a chain including previous digest  */
    char     link_path[WUBU_OS_SYMLINK_PATH_MAX];
    char     resolved[WUBU_OS_SYMLINK_PATH_MAX];
} WuBuOSSymlinkDecision;

typedef struct {
    uint64_t requests;
    uint64_t allowed;
    uint64_t denied;
    uint64_t escapes_denied;
    uint64_t cross_task_denied;
    uint64_t uid_sticky_denied;
    uint64_t chain_bound_denied;
    uint64_t trace_records;
    uint64_t chain_digest;
} WuBuOSSymlinkStats;

typedef struct {
    WuBuOSSymlinkConfig cfg;
    WuBuOSSymlinkDecision *trace;
    uint32_t trace_count;
    uint32_t trace_cap;
    uint32_t trace_head;
    char     (*owner_links)[WUBU_OS_SYMLINK_PATH_MAX];
    uint32_t *owner_tasks;
    uint32_t owner_cap;
    uint32_t owner_count;
    uint32_t owner_head;
    uint64_t next_seq;
    uint64_t chain_digest;
    WuBuOSSymlinkStats stats;
    bool ready;
} WuBuOSSymlinkEngine;

void wubu_os_symlink_default_config(WuBuOSSymlinkConfig *cfg);
int  wubu_os_symlink_validate_config(const WuBuOSSymlinkConfig *cfg);
int  wubu_os_symlink_init(WuBuOSSymlinkEngine *engine,
                          const WuBuOSSymlinkConfig *cfg);
void wubu_os_symlink_destroy(WuBuOSSymlinkEngine *engine);

/* Policy checks.  These resolve the request and append a decision trace entry
 * but never create, unlink or open a directory entry. */
int  wubu_os_symlink_check_create(WuBuOSSymlinkEngine *engine,
                                  const WuBuOSSymlinkView *view,
                                  const char *link_path,
                                  const char *target,
                                  char *out_resolved, size_t out_cap,
                                  WuBuOSSymlinkDecision *out);
int  wubu_os_symlink_check_follow(WuBuOSSymlinkEngine *engine,
                                  const WuBuOSSymlinkView *view,
                                  const char *link_path,
                                  const WuBuOSSymlinkMeta *meta,
                                  char *out_resolved, size_t out_cap,
                                  WuBuOSSymlinkDecision *out);

/* Mediated operations.  wubu_os_symlink_create() invokes symlink() only after
 * the create policy allows the request; wubu_os_symlink_follow() resolves the
 * chain and returns the resolved target only on allow. */
int  wubu_os_symlink_create(WuBuOSSymlinkEngine *engine,
                            const WuBuOSSymlinkView *view,
                            const char *link_path,
                            const char *target,
                            char *out_resolved, size_t out_cap,
                            WuBuOSSymlinkDecision *out);
int  wubu_os_symlink_follow(WuBuOSSymlinkEngine *engine,
                            const WuBuOSSymlinkView *view,
                            const char *link_path,
                            char *out_resolved, size_t out_cap,
                            WuBuOSSymlinkDecision *out);

const WuBuOSSymlinkDecision *
     wubu_os_symlink_trace_get(const WuBuOSSymlinkEngine *engine,
                               uint32_t index);
uint32_t wubu_os_symlink_trace_count(const WuBuOSSymlinkEngine *engine);
uint64_t wubu_os_symlink_trace_digest(const WuBuOSSymlinkEngine *engine);
void  wubu_os_symlink_stats(const WuBuOSSymlinkEngine *engine,
                            WuBuOSSymlinkStats *out);

const char *wubu_os_symlink_reason_name(uint8_t reason);
const char *wubu_os_symlink_op_name(uint8_t op);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_SYMLINK_H */
/*
 * wubu_os_proc_group.h -- Process-group signal confinement for WuBuOS agents.
 *
 * An agent child may signal only processes in its own task process group.
 * The confinement table is kernel-held: a task is enrolled with the process
 * group id it owns, and every member process is registered in that task's
 * group.  A signal (kill / killpg), or a setpgid request that would leave the
 * task's group, fails closed and is recorded as a deterministic hash-chained
 * wizard-training trace.
 *
 *   * kill(pid > 1, sig): allowed only when pid is a registered member of the
 *     actor task's group.  A member of another task's group is a foreign
 *     target; an untracked pid is unknown; pid 1 is protected.
 *   * kill(0, sig): the POSIX "my own process group" form, allowed only for an
 *     enrolled actor (the kernel limits the syscall to the caller's group).
 *   * kill(-pgid, sig) / killpg(pgid, sig): allowed only for the actor's own
 *     group id.
 *   * kill(-1, sig): broadcasts to every process the caller may signal, so it
 *     always fails closed.
 *   * setpgid(pid, pgid): allowed only when pid is a member of the actor's
 *     group and the resolved target group is that same group.  Joining another
 *     task's group, creating a new group, or moving a foreign pid fails closed.
 *
 * Decisions are recorded in a bounded, seeded FNV-1a hash chain so two
 * instances fed the same request sequence produce the same trace digest.
 *
 * All capacities, the signal ceiling and the seed are supplied through
 * WuBuOSProcGroupCfg; nothing is compiled in.
 */
#ifndef WUBU_OS_PROC_GROUP_H
#define WUBU_OS_PROC_GROUP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes (negative; disjoint from other WuBuOS layers). */
#define WUBU_OS_PROC_GROUP_OK           0
#define WUBU_OS_PROC_GROUP_EINVAL      (-1)
#define WUBU_OS_PROC_GROUP_ENOMEM      (-2)
#define WUBU_OS_PROC_GROUP_EFULL       (-3)
#define WUBU_OS_PROC_GROUP_ENOTASK     (-4)
#define WUBU_OS_PROC_GROUP_EDENY       (-5) /* policy denied the operation      */
#define WUBU_OS_PROC_GROUP_ECONFLICT   (-6) /* id already bound to another row  */
#define WUBU_OS_PROC_GROUP_ESYSCALL    (-7) /* allowed, kernel call failed      */

typedef enum {
    WUBU_OS_PROC_GROUP_OP_SIGNAL = 1,  /* kill / killpg decision             */
    WUBU_OS_PROC_GROUP_OP_SETPGID = 2  /* setpgid decision                   */
} WuBuOSProcGroupOp;

typedef enum {
    WUBU_OS_PROC_GROUP_REASON_NONE = 0,
    WUBU_OS_PROC_GROUP_REASON_ALLOWED = 1,
    WUBU_OS_PROC_GROUP_REASON_BROADCAST = 2,          /* kill(-1, sig)            */
    WUBU_OS_PROC_GROUP_REASON_PROTECTED_TARGET = 3,   /* pid 1 or negative pid    */
    WUBU_OS_PROC_GROUP_REASON_FOREIGN_TARGET = 4,     /* pid in another task group */
    WUBU_OS_PROC_GROUP_REASON_UNKNOWN_TARGET = 5,     /* pid not tracked          */
    WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP = 6,      /* -pgid is not actor group */
    WUBU_OS_PROC_GROUP_REASON_GROUP_ESCAPE = 7,       /* setpgid leaves own group */
    WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP_JOIN = 8, /* setpgid joins other task */
    WUBU_OS_PROC_GROUP_REASON_INVALID_SIGNAL = 9,
    WUBU_OS_PROC_GROUP_REASON_INVALID_PGID = 10,
    WUBU_OS_PROC_GROUP_REASON_UNRESOLVED_TARGET = 11, /* pid 0 / negative pid     */
    WUBU_OS_PROC_GROUP_REASON_UNENROLLED_ACTOR = 12
} WuBuOSProcGroupReason;

typedef struct {
    uint32_t max_tasks;             /* concurrently enrolled tasks           */
    uint32_t max_members_per_task;  /* group members per task                */
    uint32_t trace_capacity;        /* retained training-trace entries       */
    int32_t  max_signal;            /* highest accepted signal number        */
    uint64_t seed;                  /* deterministic hash-chain seed         */
} WuBuOSProcGroupCfg;

typedef struct {
    bool     allowed;
    uint32_t op;                    /* WuBuOSProcGroupOp                     */
    uint32_t reason;                /* WuBuOSProcGroupReason                 */
    uint64_t seq;                   /* 0-based decision sequence             */
    uint64_t digest;                /* deterministic digest of the request   */
    uint64_t chain_hash;            /* trace hash-chain head after decision  */
    uint64_t actor_task_id;
    int32_t  actor_pgid;            /* actor's own group (0 if unenrolled)   */
    int32_t  target;                /* pid, -pgid, or setpgid target pid     */
    int32_t  aux;                   /* signal number or setpgid target pgid  */
    int32_t  target_group;          /* resolved group of the target (0 = n/a)*/
} WuBuOSProcGroupDecision;

typedef struct {
    uint64_t seq;
    uint64_t actor_task_id;
    uint64_t digest;
    uint64_t chain_hash;
    int32_t  actor_pgid;
    int32_t  target;
    int32_t  aux;
    int32_t  target_group;
    uint32_t op;
    uint32_t reason;
    bool     allowed;
} WuBuOSProcGroupTraceEntry;

typedef struct {
    uint64_t signal_checks;
    uint64_t signal_allowed;
    uint64_t signal_denied;
    uint64_t setpgid_checks;
    uint64_t setpgid_allowed;
    uint64_t setpgid_denied;
    uint64_t broadcast_attempts;
    uint64_t broadcast_accept_count;            /* invariant: stays 0        */
    uint64_t protected_target_attempts;
    uint64_t protected_target_accept_count;     /* invariant: stays 0        */
    uint64_t foreign_target_attempts;
    uint64_t foreign_target_accept_count;       /* invariant: stays 0        */
    uint64_t foreign_group_attempts;
    uint64_t foreign_group_accept_count;        /* invariant: stays 0        */
    uint64_t foreign_group_join_attempts;
    uint64_t foreign_group_join_accept_count;   /* invariant: stays 0        */
    uint64_t group_escape_attempts;
    uint64_t group_escape_accept_count;         /* invariant: stays 0        */
    uint64_t unknown_target_denials;
    uint64_t trace_records;
    uint64_t trace_dropped;
} WuBuOSProcGroupStats;

typedef struct {
    uint64_t task_id;
    int32_t  pgid;
    uint32_t member_count;
    uint32_t member_cap;
    int32_t *members;
    bool     in_use;
} WuBuOSProcGroupTask;

typedef struct WuBuOSProcGroup {
    WuBuOSProcGroupCfg cfg;
    WuBuOSProcGroupTask *tasks;
    WuBuOSProcGroupTraceEntry *trace;
    uint32_t task_count;
    uint32_t trace_cap;
    uint32_t trace_stored;
    uint32_t trace_next;
    uint64_t total_decisions;
    uint64_t chain;
    WuBuOSProcGroupStats stats;
    bool ready;
} WuBuOSProcGroup;

void wubu_os_proc_group_default_config(WuBuOSProcGroupCfg *cfg);
int  wubu_os_proc_group_validate_config(const WuBuOSProcGroupCfg *cfg);
int  wubu_os_proc_group_init(WuBuOSProcGroup *group,
                             const WuBuOSProcGroupCfg *cfg);
void wubu_os_proc_group_destroy(WuBuOSProcGroup *group);

/* Enroll a task that owns process group `pgid`.  The group leader pid equals
 * the group id by POSIX definition, so `pgid` is registered as the first
 * member.  Task ids and group ids must each be unique. */
int  wubu_os_proc_group_enroll_task(WuBuOSProcGroup *group,
                                    uint64_t task_id,
                                    int32_t pgid);

/* Register / unregister a process in a task's own group.  Pid 1 and pid <= 0
 * are rejected; a pid already bound to another task conflicts. */
int  wubu_os_proc_group_add_member(WuBuOSProcGroup *group,
                                   uint64_t task_id,
                                   int32_t pid);
int  wubu_os_proc_group_remove_member(WuBuOSProcGroup *group,
                                      uint64_t task_id,
                                      int32_t pid);

/* Release a task (and its members) when the task exits. */
int  wubu_os_proc_group_release_task(WuBuOSProcGroup *group, uint64_t task_id);

uint32_t wubu_os_proc_group_task_count(const WuBuOSProcGroup *group);
int      wubu_os_proc_group_member_count(const WuBuOSProcGroup *group,
                                         uint64_t task_id,
                                         uint32_t *out_count);

/* Pure policy checks: always record one decision and return OK for a recorded
 * decision.  Inspect `out->allowed` for the verdict.  Invalid arguments return
 * EINVAL without a trace. */
int  wubu_os_proc_group_check_signal(WuBuOSProcGroup *group,
                                     uint64_t actor_task_id,
                                     int32_t target,
                                     int32_t signal,
                                     WuBuOSProcGroupDecision *out);
int  wubu_os_proc_group_check_killpg(WuBuOSProcGroup *group,
                                     uint64_t actor_task_id,
                                     int32_t pgid,
                                     int32_t signal,
                                     WuBuOSProcGroupDecision *out);
int  wubu_os_proc_group_check_setpgid(WuBuOSProcGroup *group,
                                      uint64_t actor_task_id,
                                      int32_t target_pid,
                                      int32_t target_pgid,
                                      WuBuOSProcGroupDecision *out);

/* Check then enforce through the kernel.  A denied operation never reaches
 * kill(2)/setpgid(2).  Returns OK only when the kernel call succeeded. */
int  wubu_os_proc_group_signal(WuBuOSProcGroup *group,
                               uint64_t actor_task_id,
                               int32_t target,
                               int32_t signal,
                               WuBuOSProcGroupDecision *out);
int  wubu_os_proc_group_killpg(WuBuOSProcGroup *group,
                               uint64_t actor_task_id,
                               int32_t pgid,
                               int32_t signal,
                               WuBuOSProcGroupDecision *out);
int  wubu_os_proc_group_setpgid(WuBuOSProcGroup *group,
                                uint64_t actor_task_id,
                                int32_t target_pid,
                                int32_t target_pgid,
                                WuBuOSProcGroupDecision *out);

uint32_t wubu_os_proc_group_trace_count(const WuBuOSProcGroup *group);
int      wubu_os_proc_group_trace_get(const WuBuOSProcGroup *group,
                                      uint32_t index,
                                      WuBuOSProcGroupTraceEntry *out);
uint64_t wubu_os_proc_group_trace_seq(const WuBuOSProcGroup *group);
uint64_t wubu_os_proc_group_trace_digest(const WuBuOSProcGroup *group);
void     wubu_os_proc_group_stats(const WuBuOSProcGroup *group,
                                  WuBuOSProcGroupStats *out);

const char *wubu_os_proc_group_op_name(uint32_t op);
const char *wubu_os_proc_group_reason_name(uint32_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_PROC_GROUP_H */
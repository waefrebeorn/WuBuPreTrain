/*
 * wubu_os_task_stop.h -- WuBuOS task stop bound to the real process identity.
 *
 * A task id is bound to the Linux process identity it actually names: pid plus
 * the kernel start-time tick and boot id captured from /proc.  Binding expands
 * the task to its live process tree (descendants plus, when the root leads its
 * own process group/session, the group/session members) and records the
 * deepest live descendant as the real process rather than the wrapper.
 *
 * Stop requests are verified against that identity.  A request that names only
 * a wrapper while the real process is alive is rejected, a stale identity from
 * a reused pid is never signalled, and a stop only succeeds after the bound
 * tree has no live (non-zombie) members left.  Every decision emits a stable
 * event trace that downstream wizard training can consume as a trajectory.
 *
 * All bounds, grace windows and signals are supplied through
 * WuBuOsTaskStopConfig; nothing is compiled into this module.
 */
#ifndef WUBU_OS_TASK_STOP_H
#define WUBU_OS_TASK_STOP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "wubu_os.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_TASK_STOP_BOOT_ID_MAX   37u   /* 36-byte UUID + NUL             */
#define WUBU_OS_TASK_STOP_TRACE_MAX     64u
#define WUBU_OS_TASK_STOP_JSON_MAX      4096u

/* Task-stop status codes (negative; disjoint from other WuBuOS layers). */
#define WUBU_OS_TASK_STOP_ENOTFOUND      (-18)
#define WUBU_OS_TASK_STOP_EBOUND         (-19)
#define WUBU_OS_TASK_STOP_EWRAPPER       (-20)
#define WUBU_OS_TASK_STOP_EIDENTITY      (-21)
#define WUBU_OS_TASK_STOP_ESURVIVOR      (-22)
#define WUBU_OS_TASK_STOP_EUNSUPPORTED   (-23)

typedef struct {
    bool     valid;
    pid_t    pid;
    uint64_t start_ticks;                  /* /proc/<pid>/stat field 22       */
    char     boot_id[WUBU_OS_TASK_STOP_BOOT_ID_MAX];
} WuBuOsProcessIdentity;

typedef struct {
    uint32_t max_tasks;                    /* concurrently bound task ids     */
    uint32_t max_tree_members;             /* bound process-tree width        */
    uint32_t poll_ms;                      /* liveness poll interval          */
    uint32_t term_grace_ms;                /* graceful window after term sig  */
    uint32_t kill_grace_ms;                /* forced window after kill sig    */
    int      term_signal;                  /* graceful signal (config)        */
    int      kill_signal;                  /* forced signal (config)          */
} WuBuOsTaskStopConfig;

typedef enum {
    WUBU_OS_TASK_STOP_OUTCOME_NONE = 0,
    WUBU_OS_TASK_STOP_OUTCOME_BOUND = 1,
    WUBU_OS_TASK_STOP_OUTCOME_STOPPED = 2,
    WUBU_OS_TASK_STOP_OUTCOME_ALREADY_STOPPED = 3,
    WUBU_OS_TASK_STOP_OUTCOME_REJECTED_WRAPPER = 4,
    WUBU_OS_TASK_STOP_OUTCOME_REJECTED_IDENTITY = 5,
    WUBU_OS_TASK_STOP_OUTCOME_SURVIVOR = 6,
    WUBU_OS_TASK_STOP_OUTCOME_UNSUPPORTED = 7,
    WUBU_OS_TASK_STOP_OUTCOME_NOT_BOUND = 8
} WuBuOsTaskStopOutcome;

typedef enum {
    WUBU_OS_TASK_STOP_EVENT_BIND = 1,
    WUBU_OS_TASK_STOP_EVENT_REQUEST_REAL = 2,
    WUBU_OS_TASK_STOP_EVENT_REQUEST_TASK = 3,
    WUBU_OS_TASK_STOP_EVENT_WRAPPER_REJECTED = 4,
    WUBU_OS_TASK_STOP_EVENT_IDENTITY_REJECTED = 5,
    WUBU_OS_TASK_STOP_EVENT_ALREADY_STOPPED = 6,
    WUBU_OS_TASK_STOP_EVENT_TERM_SIGNAL = 7,
    WUBU_OS_TASK_STOP_EVENT_KILL_SIGNAL = 8,
    WUBU_OS_TASK_STOP_EVENT_SURVIVOR = 9,
    WUBU_OS_TASK_STOP_EVENT_STOPPED = 10
} WuBuOsTaskStopEventCode;

typedef struct {
    uint32_t seq;                          /* monotonic event ordinal         */
    uint32_t code;                         /* WuBuOsTaskStopEventCode         */
    uint32_t member;                       /* normalized member slot, not pid */
    int32_t  detail;                       /* count or identity classification*/
} WuBuOsTaskStopTraceEvent;

typedef struct {
    uint64_t task_id;
    int      rc;
    uint32_t outcome;                      /* WuBuOsTaskStopOutcome           */
    bool     accepted;                     /* true only for a verified stop   */
    bool     wrapper_only;                 /* wrapper named while real alive  */
    bool     pid_reuse;                    /* request identity is stale       */
    bool     real_resolved;                /* real process identity captured  */
    pid_t    root_pid;
    pid_t    real_pid;
    pid_t    pgid;
    pid_t    sid;
    uint32_t initial_members;
    uint32_t final_members;
    uint64_t signals_sent;
    uint32_t surviving_processes;
    uint32_t trace_len;
    uint64_t trace_digest;
    WuBuOsTaskStopTraceEvent trace[WUBU_OS_TASK_STOP_TRACE_MAX];
} WuBuOsTaskStopDecision;

typedef struct {
    uint64_t tasks_bound;
    uint64_t tasks_stopped;
    uint64_t stop_requests;
    uint64_t wrapper_only_stop_requests;
    uint64_t wrapper_only_stop_accepts;
    uint64_t identity_mismatches;
    uint64_t pid_reuse_rejections;
    uint64_t surviving_process_after_stop;
} WuBuOsTaskStopStats;

struct WuBuOsTaskStopEntry;

typedef struct {
    WuBuOsTaskStopConfig cfg;
    struct WuBuOsTaskStopEntry *entries;
    uint32_t task_count;
    char     boot_id[WUBU_OS_TASK_STOP_BOOT_ID_MAX];
    bool     boot_id_ok;
    WuBuOsTaskStopStats stats;
    WuBuOsTaskStopDecision last;
} WuBuOsTaskStopRegistry;

void wubu_os_task_stop_default_config(WuBuOsTaskStopConfig *cfg);
int  wubu_os_task_stop_validate_config(const WuBuOsTaskStopConfig *cfg);

int  wubu_os_task_stop_init(WuBuOsTaskStopRegistry *reg,
                            const WuBuOsTaskStopConfig *cfg);
void wubu_os_task_stop_destroy(WuBuOsTaskStopRegistry *reg);

/* Process identity helpers (Linux /proc). */
int  wubu_os_task_stop_read_identity(pid_t pid, WuBuOsProcessIdentity *out);
bool wubu_os_task_stop_identity_equal(const WuBuOsProcessIdentity *a,
                                      const WuBuOsProcessIdentity *b);
/* Returns 1 when the exact identity is live, 0 when gone/reused, <0 on error. */
int  wubu_os_task_stop_identity_live(const WuBuOsProcessIdentity *id);

/* Bind a task id to the live process tree rooted at root_pid. */
int  wubu_os_task_stop_bind(WuBuOsTaskStopRegistry *reg, uint64_t task_id,
                            pid_t root_pid, WuBuOsTaskStopDecision *out);

/*
 * Stop a bound task.  When requested is non-NULL it must name the recorded
 * real process identity, not a wrapper/helper identity.  A NULL request stops
 * by task id and still verifies the whole bound tree is gone.
 */
int  wubu_os_task_stop_stop(WuBuOsTaskStopRegistry *reg, uint64_t task_id,
                            const WuBuOsProcessIdentity *requested,
                            WuBuOsTaskStopDecision *out);

int  wubu_os_task_stop_unbind(WuBuOsTaskStopRegistry *reg, uint64_t task_id);

/* Deterministic digest (pids excluded) and wizard-training trace JSON. */
uint64_t wubu_os_task_stop_trace_digest(const WuBuOsTaskStopDecision *decision);
int  wubu_os_task_stop_decision_json(const WuBuOsTaskStopDecision *decision,
                                     char *out, size_t cap, size_t *out_len);
void wubu_os_task_stop_stats(const WuBuOsTaskStopRegistry *reg,
                             WuBuOsTaskStopStats *out);
const char *wubu_os_task_stop_outcome_name(uint32_t outcome);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_TASK_STOP_H */
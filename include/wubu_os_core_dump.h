/*
 * wubu_os_core_dump.h -- Fail-closed core-dump suppression for WuBuOS agent
 *                        children.
 *
 * A crashing agent child can spill registered secrets and task memory into a
 * core dump on disk.  This layer closes that path before the child reaches
 * execve and then verifies that no dump artifact appeared afterwards:
 *
 *   1. Launch decision: a launch is accepted only when the child will run
 *      with zero soft and hard RLIMIT_CORE limits, the pre-exec hook is
 *      armed, and the kernel is not configured to pipe core dumps to a
 *      user-space handler (which ignores RLIMIT_CORE).  Anything else fails
 *      closed.
 *   2. Child hook: `wubu_os_core_dump_child_apply` installs the zero limits,
 *      verifies the readback, and (on Linux) clears the dumpable attribute.
 *      It is meant to be called after fork() and before execve().
 *   3. Artifact check: before a launch the artifact directory is snapshotted;
 *      after the child exits any newly appeared dump artifact is rejected and
 *      never treated as an allowed artifact.  When `artifact_dir` is empty a
 *      spawn scans the child's working directory, where a relative
 *      `core_pattern` writes the dump.
 *
 * Every decision is recorded in an ordered, chained trace that is
 * deterministic for a fixed sequence of decisions and can be exported as
 * NDJSON wizard-training traces.
 *
 * Nothing about the policy is compiled into the module: limits, enforcement
 * switches, trace bounds, artifact directory and artifact name patterns are
 * all supplied by WuBuOSCoreDumpCfg.  Timeless naming: no version-coded
 * symbols.
 */
#ifndef WUBU_OS_CORE_DUMP_H
#define WUBU_OS_CORE_DUMP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_CORE_DUMP_PATH_MAX      512u
#define WUBU_OS_CORE_DUMP_PATTERN_MAX   64u
#define WUBU_OS_CORE_DUMP_PATTERNS_MAX  8u
#define WUBU_OS_CORE_DUMP_NAME_MAX      64u

/* Engine-layer status codes (negative, disjoint from kernel/agent/shell). */
#define WUBU_OS_CORE_DUMP_OK          0
#define WUBU_OS_CORE_DUMP_EINVAL      (-30)
#define WUBU_OS_CORE_DUMP_EBOUND      (-31)
#define WUBU_OS_CORE_DUMP_ELAUNCH     (-32)
#define WUBU_OS_CORE_DUMP_EAPPLY      (-33)
#define WUBU_OS_CORE_DUMP_EVERIFY     (-34)
#define WUBU_OS_CORE_DUMP_EARTIFACT   (-35)
#define WUBU_OS_CORE_DUMP_ECHILD      (-36)
#define WUBU_OS_CORE_DUMP_ETRACE      (-37)
#define WUBU_OS_CORE_DUMP_ECORE       (-38)
#define WUBU_OS_CORE_DUMP_EIO         (-39)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    bool     enforce_disable;      /* must stay true: dumps are suppressed   */
    bool     apply_before_exec;    /* must stay true: child hook is armed    */
    bool     harden_dumpable;      /* Linux: clear PR_SET_DUMPABLE in child  */
    uint64_t soft_limit;           /* RLIMIT_CORE soft limit applied (zero)  */
    uint64_t hard_limit;           /* RLIMIT_CORE hard limit applied (zero)  */
    uint32_t trace_capacity;       /* retained in-memory decision records    */
    bool     trace_enabled;        /* append NDJSON decision records         */
    bool     trace_sync;           /* fsync each NDJSON record               */
    char     trace_path[WUBU_OS_CORE_DUMP_PATH_MAX];
    char     artifact_dir[WUBU_OS_CORE_DUMP_PATH_MAX]; /* "" = cwd           */
    char     core_pattern_override[WUBU_OS_CORE_DUMP_PATH_MAX]; /* test seam  */
    uint32_t artifact_pattern_count;
    char     artifact_patterns[WUBU_OS_CORE_DUMP_PATTERNS_MAX]
                               [WUBU_OS_CORE_DUMP_PATTERN_MAX];
} WuBuOSCoreDumpCfg;

/* ==========================================================================
 * Decision trace (deterministic, chained, wizard-training ready)
 * ========================================================================== */

typedef enum {
    WUBU_OS_CORE_DUMP_KIND_LAUNCH      = 1,
    WUBU_OS_CORE_DUMP_KIND_CHILD_APPLY = 2,
    WUBU_OS_CORE_DUMP_KIND_ARTIFACT    = 3
} WuBuOSCoreDumpKind;

typedef enum {
    WUBU_OS_CORE_DUMP_VERDICT_DENY  = 0,
    WUBU_OS_CORE_DUMP_VERDICT_ALLOW = 1
} WuBuOSCoreDumpVerdict;

typedef enum {
    WUBU_OS_CORE_DUMP_REASON_LAUNCH_OK              = 0,
    WUBU_OS_CORE_DUMP_REASON_DISABLED_BY_POLICY     = 1,
    WUBU_OS_CORE_DUMP_REASON_NONZERO_LIMIT          = 2,
    WUBU_OS_CORE_DUMP_REASON_HOOK_DISABLED          = 3,
    WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_PIPE      = 4,
    WUBU_OS_CORE_DUMP_REASON_CORE_PATTERN_UNREADABLE = 5,
    WUBU_OS_CORE_DUMP_REASON_RLIMIT_UNREADABLE      = 6,
    WUBU_OS_CORE_DUMP_REASON_CHILD_APPLIED          = 7,
    WUBU_OS_CORE_DUMP_REASON_CHILD_APPLY_FAILED     = 8,
    WUBU_OS_CORE_DUMP_REASON_ARTIFACT_NONE          = 9,
    WUBU_OS_CORE_DUMP_REASON_ARTIFACT_FOUND         = 10,
    WUBU_OS_CORE_DUMP_REASON_ARTIFACT_UNREADABLE    = 11,
    WUBU_OS_CORE_DUMP_REASON_CHILD_CORE_REPORTED    = 12
} WuBuOSCoreDumpReason;

typedef struct {
    uint64_t seq;            /* monotonic decision sequence              */
    uint32_t kind;           /* WuBuOSCoreDumpKind                       */
    uint32_t verdict;        /* WuBuOSCoreDumpVerdict                    */
    uint32_t reason;         /* WuBuOSCoreDumpReason                     */
    int32_t  pid;            /* child pid when known, else 0             */
    int32_t  exit_code;      /* child exit code when known, else 0       */
    int32_t  term_signal;    /* child terminating signal, 0 if none      */
    uint64_t detail_hash;    /* hash of the artifact name, 0 if none     */
    uint64_t chain;          /* chained digest through this decision     */
} WuBuOSCoreDumpDecision;

typedef struct {
    uint64_t launch_attempts;
    uint64_t launch_accepted;
    uint64_t launch_rejected;
    uint64_t dump_enabled_attempts;
    uint64_t dump_enabled_rejected;
    uint64_t dump_enabled_accept_count;   /* must stay zero              */
    uint64_t pipe_handler_rejected;
    uint64_t child_apply_attempts;
    uint64_t child_apply_failures;
    uint64_t artifact_checks;
    uint64_t artifact_rejections;
    uint64_t dump_artifact_accept_count;  /* must stay zero              */
    uint64_t crashing_children;
    uint64_t crashing_children_with_core;
    uint64_t trace_records;
    uint64_t trace_dropped;
} WuBuOSCoreDumpStats;

typedef struct {
    WuBuOSCoreDumpCfg cfg;
    WuBuOSCoreDumpDecision *trace;
    uint32_t trace_cap;
    uint32_t trace_head;
    uint32_t trace_count;
    int      trace_fd;
    uint64_t trace_hash;
    uint64_t seq;
    char   **artifact_baseline;
    uint32_t artifact_baseline_count;
    WuBuOSCoreDumpStats stats;
    bool     ready;
} WuBuOSCoreDumpEngine;

typedef struct {
    int      launch_rc;          /* launch decision status                  */
    int      artifact_rc;        /* post-exit artifact check status         */
    pid_t    pid;
    int      exit_code;
    int      term_signal;
    bool     core_dumped;        /* kernel reported a core dump             */
    uint32_t new_artifact_count; /* new dump artifacts seen after exit      */
    char     artifact_name[WUBU_OS_CORE_DUMP_NAME_MAX];
} WuBuOSCoreDumpSpawnResult;

/* ==========================================================================
 * API
 * ========================================================================== */

void wubu_os_core_dump_default_cfg(WuBuOSCoreDumpCfg *cfg);
int  wubu_os_core_dump_validate_cfg(const WuBuOSCoreDumpCfg *cfg);

int  wubu_os_core_dump_init(WuBuOSCoreDumpEngine *engine,
                            const WuBuOSCoreDumpCfg *cfg);
void wubu_os_core_dump_destroy(WuBuOSCoreDumpEngine *engine);

/* Pre-launch fail-closed decision; records a LAUNCH decision in the trace. */
int  wubu_os_core_dump_check_launch(WuBuOSCoreDumpEngine *engine,
                                    WuBuOSCoreDumpDecision *out);

/* In-child pre-exec hook: install zero RLIMIT_CORE and verify the readback. */
int  wubu_os_core_dump_child_apply(const WuBuOSCoreDumpCfg *cfg);

/* Snapshot matching dump artifacts before a launch. */
int  wubu_os_core_dump_snapshot_artifacts(WuBuOSCoreDumpEngine *engine);

/* Reject any dump artifact that appeared after the snapshot. */
int  wubu_os_core_dump_check_artifacts(WuBuOSCoreDumpEngine *engine,
                                        WuBuOSCoreDumpDecision *out,
                                        char *artifact_name,
                                        size_t artifact_name_cap,
                                        uint32_t *new_artifact_count);

/* fork + child_apply + execve; snapshots and verifies dump artifacts. */
int  wubu_os_core_dump_spawn(WuBuOSCoreDumpEngine *engine,
                             char *const argv[],
                             char *const envp[],
                             const char *cwd,
                             WuBuOSCoreDumpSpawnResult *out);

/* Trace accessors and canonical NDJSON export. */
uint32_t wubu_os_core_dump_trace_count(const WuBuOSCoreDumpEngine *engine);
const WuBuOSCoreDumpDecision *wubu_os_core_dump_trace_get(
    const WuBuOSCoreDumpEngine *engine, uint32_t index);
uint64_t wubu_os_core_dump_trace_digest(const WuBuOSCoreDumpEngine *engine);
int      wubu_os_core_dump_export_ndjson(const WuBuOSCoreDumpEngine *engine,
                                         FILE *fp);
const WuBuOSCoreDumpStats *wubu_os_core_dump_stats(
    const WuBuOSCoreDumpEngine *engine);

/* Trace vocabulary (stable strings for NDJSON traces). */
const char *wubu_os_core_dump_kind_name(uint32_t kind);
const char *wubu_os_core_dump_verdict_name(uint32_t verdict);
const char *wubu_os_core_dump_reason_name(uint32_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_CORE_DUMP_H */

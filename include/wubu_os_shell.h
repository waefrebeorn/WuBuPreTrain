/*
 * wubu_os_shell.h -- persistent, sandboxed shell session manager for WuBuOS.
 *
 * A session survives across tool turns: its working directory, action journal
 * and telemetry stream are persisted under a host-owned state directory.  Each
 * action is validated against an explicit capability + path policy before it
 * is dispatched, is appended to the journal, and is recorded as an NDJSON
 * telemetry event.  Commands execute in their own process group; the manager
 * becomes a child subreaper, reaps all descendants when a command finishes,
 * and fails closed on every sandbox escape attempt.
 *
 * Every resource limit, capability flag and deny-list entry is carried by
 * WuBuOSShellConfig; nothing is compiled into the module.
 *
 * The interpreter launch itself is never a raw execve(): the configured
 * interpreter is authorized through wubu_os_exec_allow and executed with
 * fexecve() on the authorized descriptor.  A caller can attach a
 * WuBuOSExecAllow policy to additionally confine command-position exec paths
 * and restrict the child PATH to allow-listed basenames.
 */
#ifndef WUBU_OS_SHELL_H
#define WUBU_OS_SHELL_H

#include <stdbool.h>
#include <stdint.h>

#include "wubu_os_approval_bind.h"
#include "wubu_os_taint_log.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct WuBuOSExecAllow WuBuOSExecAllow;
typedef struct WuBuOSLandlockDomain WuBuOSLandlockDomain;
typedef struct WuBuOSProcGroup WuBuOSProcGroup;
typedef struct WuBuOSSeccompPolicy WuBuOSSeccompPolicy;
typedef struct WuBuOSShellSession WuBuOSShellSession;

typedef enum {
    WUBU_OS_SHELL_POLICY_ALLOW = 0,
    WUBU_OS_SHELL_POLICY_DENY  = 1
} WuBuOSShellPolicy;

#define WUBU_OS_SHELL_PATH_MAX       1024u
#define WUBU_OS_SHELL_ID_MAX         64u
#define WUBU_OS_SHELL_CMD_MAX        4096u
#define WUBU_OS_SHELL_LINE_MAX       (2u * WUBU_OS_SHELL_CMD_MAX + 1024u)
#define WUBU_OS_SHELL_PREVIEW_MAX    512u
#define WUBU_OS_SHELL_DENY_MAX       16u
#define WUBU_OS_SHELL_DENY_LEN       32u
#define WUBU_OS_SHELL_TOKENS_MAX     128u
#define WUBU_OS_SHELL_TOKEN_LEN      256u

/* Session-manager status codes (negative, disjoint from kernel/agent). */
#define WUBU_OS_SHELL_OK         0
#define WUBU_OS_SHELL_EDENIED    (-1)
#define WUBU_OS_SHELL_ETIMEOUT   (-2)
#define WUBU_OS_SHELL_ECANCEL    (-3)
#define WUBU_OS_SHELL_ECORRUPT   (-4)
#define WUBU_OS_SHELL_EFULL      (-5)
#define WUBU_OS_SHELL_ESTATE     (-6)
#define WUBU_OS_SHELL_EINVAL     (-7)
#define WUBU_OS_SHELL_ETAINT     (-8)
#define WUBU_OS_SHELL_EAPPROVAL  (-9)

/* Operation tag recorded for a shell effect in the taint log. */
#define WUBU_OS_SHELL_TAINT_EFFECT_KIND 0x5348u

typedef struct {
    char     sandbox_root[WUBU_OS_SHELL_PATH_MAX]; /* canonical command root */
    char     state_dir[WUBU_OS_SHELL_PATH_MAX];    /* host-owned session state */
    char     session_id[WUBU_OS_SHELL_ID_MAX];
    uint32_t max_command_bytes;      /* per-command command string cap      */
    uint32_t max_output_bytes;       /* captured stdout+stderr cap          */
    uint32_t timeout_ms;             /* per-command wall-clock limit        */
    uint32_t poll_slice_ms;          /* cancellation/timeout poll granularity */
    uint32_t max_commands;           /* session command cap                 */
    uint32_t max_journal_records;    /* journal record cap                  */
    uint32_t max_telemetry_records;  /* telemetry event cap                 */
    uint64_t max_rss_kb;             /* RLIMIT_AS ceiling for children      */
    uint32_t max_procs;              /* RLIMIT_NPROC ceiling for children   */
    uint32_t max_cpu_seconds;        /* RLIMIT_CPU ceiling for children     */
    bool     allow_network;          /* network capability (default deny)   */
    bool     allow_env_expansion;    /* allow $ / backtick / backslash      */
    bool     allow_background;       /* allow & background jobs (then reap) */
    bool     allow_compound;         /* allow ; && || | chains              */
    bool     allow_redirect;         /* allow < > redirections inside root  */
    /* Legacy compatibility opt-in, NOT confined.  When no exec-allow policy
     * is attached, the default is to fail closed (every action is denied).
     * Setting this true restores the pre-fail-closed contract: the implicit
     * interpreter-only view authorizes the launch and the child resolves
     * commands from the ordinary host PATH.  Documented as not confined. */
    bool     allow_unconfined_exec;
    bool     journal_sync;           /* fsync journal/telemetry writes      */
    bool     telemetry_enabled;      /* NDJSON action + resource telemetry  */
    char     deny_commands[WUBU_OS_SHELL_DENY_MAX][WUBU_OS_SHELL_DENY_LEN];
    uint32_t deny_command_count;
    /* Interpreter launched for each action.  Absolute paths work on their
     * own; a path relative to an attached exec-allow view is resolved
     * against that view. */
    char     exec_interpreter[WUBU_OS_SHELL_PATH_MAX];
} WuBuOSShellConfig;

typedef struct {
    uint64_t seq;
    WuBuOSShellPolicy policy;        /* allow / deny                        */
    bool     escape_attempt;
    bool     denied;
    bool     timed_out;
    bool     cancelled;
    bool     background;
    int      exit_code;
    int      term_signal;
    uint32_t output_bytes;
    bool     output_truncated;
    uint64_t duration_us;
    uint64_t cpu_us;
    uint64_t max_rss_kb;
    uint64_t orphan_reaped;
    char     artifact_path[WUBU_OS_SHELL_PATH_MAX];
    char     output[WUBU_OS_SHELL_PREVIEW_MAX]; /* bounded preview bytes     */
} WuBuOSShellResult;

typedef struct {
    uint64_t commands;
    uint64_t allowed;
    uint64_t denied;
    uint64_t exec_denied;
    uint64_t taint_checked;
    uint64_t taint_denied;
    uint64_t approval_checked;
    uint64_t approval_denied;
    uint64_t sandbox_escapes;
    uint64_t timeouts;
    uint64_t cancellations;
    uint64_t orphan_reaped;
    uint64_t orphan_process_count;
    uint64_t journal_records;
    uint64_t journal_bytes;
    uint64_t telemetry_events;
    uint64_t telemetry_bytes;
    uint64_t output_bytes;
    uint64_t cpu_us;
    uint64_t max_rss_kb;
    uint64_t state_hash;
} WuBuOSShellStats;

typedef struct {
    uint64_t records;
    uint64_t mismatches;
    uint64_t torn_tail_bytes;
    uint64_t last_seq;
    uint64_t state_hash;
    bool     ok;
    bool     corruption_detected;
    char     cwd_rel[WUBU_OS_SHELL_PATH_MAX];
} WuBuOSShellReplayReport;

/* Caller-supplied irreversible-effect classifier.  Returns true when the
 * resolved command must clear the approval gate before execution. */
typedef bool (*WuBuOSShellIrreversibleFn)(void *ctx,
                                          const char *command,
                                          const char *cwd_abs,
                                          const char *interpreter);

/* Caller-supplied approval source.  Given the exact effect descriptor the
 * shell is about to execute, supply the candidate approval record and the
 * trusted-clock tick used for its validity window.  Return 0 when a candidate
 * exists (it may still be rejected by the engine); non-zero means missing. */
typedef int (*WuBuOSShellApprovalLookupFn)(void *ctx,
                                           const WuBuOSApprovalEffect *effect,
                                           WuBuOSApproval *out_approval,
                                           uint64_t *out_now);

/* Caller-supplied approval policy for the shell boundary.  Every identity,
 * policy digest, validity window and classification predicate lives here;
 * nothing is compiled into the manager. */
typedef struct {
    uint32_t effect_kind;       /* caller-defined operation tag (non-zero)    */
    uint32_t target_kind;       /* caller-defined target tag                  */
    uint64_t max_validity_window; /* 0 = defer to the approval engine config  */
    bool     require_approver;  /* require approval.approver == approver      */
    char     approver[WUBU_OS_APPROVAL_NAME_MAX];
    bool     require_policy_digest;
    uint8_t  policy_digest[WUBU_OS_APPROVAL_SHA256_BYTES];
    WuBuOSShellIrreversibleFn classify;
    void    *classify_ctx;
    WuBuOSShellApprovalLookupFn lookup;
    void    *lookup_ctx;
} WuBuOSShellApprovalConfig;

void wubu_os_shell_default_config(WuBuOSShellConfig *cfg);
int  wubu_os_shell_validate_config(const WuBuOSShellConfig *cfg);

/* Open a session and return its opaque handle.  Returns OK only when *out
 * holds an owned session; release it with wubu_os_shell_session_destroy(). */
int  wubu_os_shell_session_create(WuBuOSShellSession **out,
                                  const WuBuOSShellConfig *cfg);

/* Attach (or clear with NULL) a caller-owned executable allow policy.
 * When attached, shell interpreter launches are authorized through the
 * module and command-position path words must be allow-listed. */
int  wubu_os_shell_session_attach_exec_allow(WuBuOSShellSession *session,
                                             WuBuOSExecAllow *exec_allow);
/* Attach (or clear with NULL) a caller-owned seccomp-BPF policy.  When
 * attached, every child installs the filter immediately before fexecve and
 * fails closed if installation fails. */
int  wubu_os_shell_session_attach_seccomp(WuBuOSShellSession *session,
                                          const WuBuOSSeccompPolicy *policy);
/* Attach (or clear with NULL) a caller-owned Landlock domain.  When attached,
 * every child enforces it before fexecve and fails closed on any error. */
int  wubu_os_shell_session_attach_landlock(WuBuOSShellSession *session,
                                           WuBuOSLandlockDomain *domain);
/* Attach (or clear with NULL) a caller-owned process-group confinement table
 * and task id.  When attached, each spawned command's process group is
 * enrolled before execution and released after reaping; manager cleanup
 * signals are checked and routed through the module. */
int  wubu_os_shell_session_attach_proc_group(WuBuOSShellSession *session,
                                             WuBuOSProcGroup *group,
                                             uint64_t task_id);
/* Attach (or clear with NULL) a caller-owned pre-effect taint gate for
 * `task_id`.  When attached, every command effect is gated before launch and
 * a denial records `deny_taint`, increments `taint_denied` and returns
 * WUBU_OS_SHELL_ETAINT.  The log and task id are caller-owned. */
int  wubu_os_shell_session_attach_taint(WuBuOSShellSession *session,
                                        WuBuOSTaintLog *log,
                                        const char *task_id);
/* Attach (or clear with NULL engine) a caller-owned effect-bound approval
 * gate.  The classification predicate, approver identity, policy digest and
 * validity window are supplied in `cfg`.  A denial records `deny_approval`,
 * increments `approval_denied` and returns WUBU_OS_SHELL_EAPPROVAL.  The
 * engine and cfg contents are copied; nothing is destroyed on close. */
int  wubu_os_shell_session_attach_approval(WuBuOSShellSession *session,
                                           WuBuOSApprovalEngine *engine,
                                           const WuBuOSShellApprovalConfig *cfg);
/* Build the exact approval effect descriptor for `command` in this session.
 * Exposed so an approver can issue an approval bound to the same digest the
 * shell will check immediately before execution.  `effect_id` is derived from
 * the canonical effect content, so identical commands produce the same
 * descriptor on every invocation. */
int  wubu_os_shell_build_effect(const WuBuOSShellSession *session,
                                const WuBuOSShellApprovalConfig *cfg,
                                const char *command,
                                WuBuOSApprovalEffect *out);
/* Format the effect id the taint gate will use for the next command. */
int  wubu_os_shell_next_effect_id(const WuBuOSShellSession *session,
                                  char *buf, size_t cap);
/* Serialize the canonical typed arguments for a shell taint effect.  Returns
 * WUBU_OS_SHELL_OK and writes the byte count to *out_len; when `buf` is NULL
 * or too small, writes the required size and returns WUBU_OS_SHELL_EFULL.
 * Exposed so an operator can review exactly the bytes the shell gate checks. */
int  wubu_os_shell_serialize_taint_args(const WuBuOSShellSession *session,
                                        const char *command,
                                        void *buf, size_t cap,
                                        size_t *out_len);
int  wubu_os_shell_session_cancel(WuBuOSShellSession *session);
int  wubu_os_shell_session_close(WuBuOSShellSession *session);
void wubu_os_shell_session_destroy(WuBuOSShellSession *session);

/* Validate + journal + execute one action.  Fails closed on escapes. */
int  wubu_os_shell_session_run(WuBuOSShellSession *session, const char *command,
                               WuBuOSShellResult *out);

/* Replay the committed journal prefix without executing anything. */
int  wubu_os_shell_session_replay(const WuBuOSShellSession *session,
                                  WuBuOSShellReplayReport *out);

void wubu_os_shell_stats(const WuBuOSShellSession *session, WuBuOSShellStats *out);
const WuBuOSShellStats *wubu_os_shell_session_stats(
    const WuBuOSShellSession *session);
uint64_t wubu_os_shell_session_seq(const WuBuOSShellSession *session);
const char *wubu_os_shell_session_dir(const WuBuOSShellSession *session);
const char *wubu_os_shell_session_cwd_rel(const WuBuOSShellSession *session);
const char *wubu_os_shell_session_artifact_dir(
    const WuBuOSShellSession *session);
const char *wubu_os_shell_session_journal_path(
    const WuBuOSShellSession *session);
const char *wubu_os_shell_session_telemetry_path(
    const WuBuOSShellSession *session);
const char *wubu_os_shell_session_exec_path_dir(
    const WuBuOSShellSession *session);
bool wubu_os_shell_session_exec_path_ready(
    const WuBuOSShellSession *session);
uint32_t wubu_os_shell_session_recover_rolled_back(
    const WuBuOSShellSession *session);
uint64_t wubu_os_shell_session_recover_torn_bytes(
    const WuBuOSShellSession *session);
const char *wubu_os_shell_policy_name(WuBuOSShellPolicy policy);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_SHELL_H */
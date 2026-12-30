/*
 * wubu_os_shell_internal.h -- shared internal contract for the wubu_os_shell
 * leaves.  The public API stays in wubu_os_shell.h; this header only carries
 * the cross-leaf types and prototypes so every leaf compiles on its own.
 *
 * Leaf map:
 *   wubu_os_shell.c             session open/close/attach/cancel
 *   wubu_os_shell_run.c         session run, replay, stats, policy naming
 *   wubu_os_shell_config.c      default config + validation
 *   wubu_os_shell_util.c        time, hashing, CRC32, durable write, path
 *   wubu_os_shell_exec_allow.c  implicit interpreter policy + child PATH
 *   wubu_os_shell_json.c        JSON string/number scan helpers
 *   wubu_os_shell_redact.c      secret detection + command redaction
 *   wubu_os_shell_tokenize.c    tokenizer, path-like test, deferred builtins
 *   wubu_os_shell_policy.c      capability/exec-allow/quoted-payload policy
 *   wubu_os_shell_journal.c     journal record ser/de, CRC, crash scan
 *   wubu_os_shell_telemetry.c   NDJSON action telemetry
 *   wubu_os_shell_commit.c      journal + telemetry + stats for one action
 *   wubu_os_shell_reap.c        rusage, group signal, orphan reaping
 *   wubu_os_shell_exec.c        fork/exec of one validated command
 */
#ifndef WUBU_OS_SHELL_INTERNAL_H
#define WUBU_OS_SHELL_INTERNAL_H

#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_shell.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>
#include <sys/resource.h>

#include "wubu_os_exec_allow.h"
#include "wubu_os_landlock.h"
#include "wubu_os_proc_group.h"
#include "wubu_os_seccomp.h"

struct WuBuOSShellSession {
    WuBuOSShellConfig cfg;
    char     root_real[WUBU_OS_SHELL_PATH_MAX];
    char     state_real[WUBU_OS_SHELL_PATH_MAX];
    char     session_dir[WUBU_OS_SHELL_PATH_MAX];
    char     journal_path[WUBU_OS_SHELL_PATH_MAX];
    char     telemetry_path[WUBU_OS_SHELL_PATH_MAX];
    char     artifact_dir[WUBU_OS_SHELL_PATH_MAX];
    char     cwd_rel[WUBU_OS_SHELL_PATH_MAX];
    char     cwd_abs[WUBU_OS_SHELL_PATH_MAX];
    int      journal_fd;
    int      telemetry_fd;
    uint64_t seq;
    uint64_t state_hash;
    uint64_t journal_records;
    uint64_t telemetry_events;
    uint64_t journal_bytes;
    uint64_t telemetry_bytes;
    uint32_t recover_rolled_back;
    uint64_t recover_torn_bytes;
    bool     recovered;
    _Atomic int cancel_requested;
    bool     ready;
    WuBuOSExecAllow *exec_allow;
    WuBuOSExecAllow  implicit_exec;
    char     implicit_interpreter[WUBU_OS_SHELL_PATH_MAX];
    bool     implicit_exec_ready;
    char     exec_path_dir[WUBU_OS_SHELL_PATH_MAX];
    bool     exec_path_ready;
    const WuBuOSSeccompPolicy *seccomp_policy;
    WuBuOSLandlockDomain *landlock_domain;
    WuBuOSProcGroup *proc_group;
    uint64_t proc_group_task_id;
    /* Optional caller-owned taint gate.  When attached, every command effect
     * is gated after lexical/exec-allow checks and before the interpreter is
     * launched; a tainted, unreviewed or unloggable effect is denied. */
    WuBuOSTaintLog *taint_log;
    char     taint_task_id[WUBU_OS_TAINT_LOG_NAME_MAX];
    /* Optional caller-owned approval binding.  When attached, commands the
     * caller classifies as irreversible must present an approval bound to the
     * exact effect digest before the interpreter is launched. */
    WuBuOSApprovalEngine *approval_engine;
    WuBuOSShellApprovalConfig approval_cfg;
    WuBuOSShellStats stats;
};

/* ---- tokenizer types (wubu_os_shell_tokenize.c) ---- */
enum {
    SHELL_TOK_WORD = 0,
    SHELL_TOK_COMPOUND = 1,
    SHELL_TOK_BACKGROUND = 2,
    SHELL_TOK_REDIRECT = 3
};

typedef struct {
    char     word[WUBU_OS_SHELL_TOKENS_MAX][WUBU_OS_SHELL_TOKEN_LEN];
    uint8_t  kind[WUBU_OS_SHELL_TOKENS_MAX];
    uint32_t count;
    bool     has_compound;
    bool     has_background;
    bool     has_redirect;
    bool     overflow;
} ShellTokens;


/* ---- policy verdict (wubu_os_shell_policy.c) ---- */
typedef struct {
    bool denied;
    bool escape;
    bool background;
    bool compound;
    bool redirect;
    char reason[128];
} ShellPolicyVerdict;

/* ---- journal record (wubu_os_shell_journal.c) ---- */
typedef struct {
    uint64_t seq;
    char     cwd[WUBU_OS_SHELL_PATH_MAX];
    char     cmd[WUBU_OS_SHELL_CMD_MAX];
    int      policy;
    int      escape;
    int      exit_code;
    int      term_signal;
    int      timed_out;
    int      cancelled;
    uint64_t duration_us;
    uint64_t state_hash;
} ShellRecord;

typedef struct {
    uint64_t records;
    uint64_t last_seq;
    uint64_t state_hash;
    uint64_t torn_bytes;
    uint64_t truncate_to;
    char     cwd[WUBU_OS_SHELL_PATH_MAX];
    bool     corruption;
} ShellScanReport;

/* ---- telemetry event (wubu_os_shell_telemetry.c) ---- */
typedef struct {
    const char *action;
    const char *cmd_redacted;
    uint64_t seq;
    uint64_t duration_us;
    uint64_t cpu_us;
    uint64_t max_rss_kb;
    int exit_code;
    int term_signal;
    bool timed_out;
    bool cancelled;
    bool escape;
    bool background;
    uint32_t output_bytes;
    const char *policy;
} ShellTelemetry;

/* ---- util (wubu_os_shell_util.c) ---- */
uint64_t shell_now_us(void);
void     shell_sleep_us(uint64_t us);
uint64_t shell_fnv_mix_u64(uint64_t h, uint64_t v);
uint64_t shell_fnv_mix_str(uint64_t h, const char *s);
uint64_t shell_state_seed(const char *session_id, const char *root);
uint32_t shell_crc32(const void *data, size_t len);
bool     shell_write_all(int fd, const void *buf, size_t len);
int      shell_mkdir_p(const char *path, mode_t mode);
bool     shell_path_within(const char *root, const char *path);
bool     shell_join_path(char *out, size_t cap, const char *base,
                         const char *leaf);
bool     shell_split_exec_path(const char *path, char *dir, size_t dir_cap,
                               char *base, size_t base_cap);

/* ---- exec allow policy (wubu_os_shell_exec_allow.c) ---- */
int               shell_init_implicit_exec(WuBuOSShellSession *s);
int               shell_exec_path_rebuild(WuBuOSShellSession *s,
                                          WuBuOSExecAllow *policy);
WuBuOSExecAllow  *shell_effective_policy(WuBuOSShellSession *s);
bool              shell_lexical_join(const char *cwd_abs, const char *token,
                                     char *out, size_t cap);

/* ---- JSON helpers (wubu_os_shell_json.c) ---- */
int    shell_hex_val(char c);
bool   shell_json_get_str(const char *line, const char *key,
                          char *out, size_t cap);
bool   shell_json_get_u64(const char *line, const char *key, uint64_t *out);

/* ---- secret redaction (wubu_os_shell_redact.c) ---- */
size_t shell_redact_command(const char *cmd, char *out, size_t cap);

/* ---- tokenizer (wubu_os_shell_tokenize.c) ---- */
void shell_tokenize(const char *cmd, ShellTokens *t);
bool shell_token_is_pathlike(const char *tok);
bool shell_token_is_deferred_builtin(const char *tok);

/* ---- policy (wubu_os_shell_policy.c) ---- */
void shell_policy_eval(const WuBuOSShellSession *s, const char *cmd,
                       ShellPolicyVerdict *v);
bool shell_exec_allow_validate(const WuBuOSShellSession *s,
                               const WuBuOSExecAllow *ea, const char *cmd,
                               char *reason, size_t reason_cap);

/* ---- journal (wubu_os_shell_journal.c) ---- */
uint64_t shell_digest_record(uint64_t h, const ShellRecord *r);
int      shell_record_build(const ShellRecord *r, char *line, size_t cap);
int      shell_scan_journal(const char *path, uint64_t seed,
                            ShellScanReport *rep);

/* ---- telemetry (wubu_os_shell_telemetry.c) ---- */
int shell_write_telemetry(WuBuOSShellSession *s, const ShellTelemetry *t);

/* ---- commit (wubu_os_shell_commit.c) ---- */
int shell_commit_action(WuBuOSShellSession *s, const char *cwd_rel,
                        const char *cmd_redacted, WuBuOSShellPolicy policy,
                        bool escape, int exit_code, int term_signal,
                        bool timed_out, bool cancelled, uint64_t duration_us,
                        const ShellTelemetry *tmpl, uint64_t *out_seq);

/* ---- reaping (wubu_os_shell_reap.c) ---- */
uint64_t shell_rusage_cpu_us(const struct rusage *ru);
void     shell_signal_group(WuBuOSShellSession *s, pid_t pgid, int sig);
uint64_t shell_reap_group(WuBuOSShellSession *s, pid_t pgid,
                          pid_t direct_pid, bool *leftover);

/* ---- execution (wubu_os_shell_exec.c) ---- */
int shell_exec_command(WuBuOSShellSession *s, const char *cmd,
                       WuBuOSShellResult *out, int interp_fd);

/* ---- SHA-256 (wubu_os_shell_util.c) ---- */
typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} ShellSha256;
void shell_sha256_init(ShellSha256 *s);
void shell_sha256_update(ShellSha256 *s, const void *data, size_t len);
void shell_sha256_final(ShellSha256 *s, uint8_t out[32]);
void shell_put_u32_le(uint8_t *p, uint32_t v);

/* ---- pre-effect gates (wubu_os_shell_run.c) ---- */
int shell_taint_precheck(WuBuOSShellSession *s, const char *command,
                         WuBuOSShellResult *out, ShellTelemetry *tmpl);
int shell_approval_precheck(WuBuOSShellSession *s, const char *command,
                            WuBuOSShellResult *out, ShellTelemetry *tmpl);

/* ---- session (wubu_os_shell.c) ---- */
int shell_cwd_abs_from_rel(WuBuOSShellSession *s);

#endif /* WUBU_OS_SHELL_INTERNAL_H */

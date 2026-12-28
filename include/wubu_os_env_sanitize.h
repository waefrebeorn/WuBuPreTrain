/*
 * wubu_os_env_sanitize.h -- Child environment sanitization for WuBuOS.
 *
 * Rebuilds the environment a child process inherits from a caller-supplied
 * allowlist.  Inherited secrets, loader-control variables, shell/interpreter
 * injection variables and every non-allowlisted name are dropped before exec.
 * A build or launch that would retain a forbidden or non-allowlisted variable
 * fails closed (the output environment is left empty and an error returned).
 * Every decision is recorded in a deterministic, chained trace that can be
 * consumed later as a wizard-training signal; variable values are never
 * written to the trace or journal.
 *
 * Nothing is compiled into the module: entry/byte/value caps, trace capacity,
 * allowlist matching mode and journal settings are carried by
 * WuBuOSEnvSanitizeCfg.  The allowlist itself is always supplied by the caller
 * and may not re-admit a forbidden loader or secret name.
 */
#ifndef WUBU_OS_ENV_SANITIZE_H
#define WUBU_OS_ENV_SANITIZE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_ENV_NAME_MAX 128u
#define WUBU_OS_ENV_PATH_MAX 512u

/* Engine-layer status codes (negative, disjoint from kernel/errno codes). */
#define WUBU_OS_ENV_OK           0
#define WUBU_OS_ENV_EINVAL       (-30)
#define WUBU_OS_ENV_EBOUND       (-31)
#define WUBU_OS_ENV_EFORBIDDEN   (-32)
#define WUBU_OS_ENV_ENOTALLOWED  (-33)
#define WUBU_OS_ENV_EMISSING     (-34)
#define WUBU_OS_ENV_EDUPLICATE   (-35)
#define WUBU_OS_ENV_EJOURNAL     (-36)
#define WUBU_OS_ENV_EEXEC        (-37)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_inherited_entries; /* reject pathological inherited env    */
    uint32_t max_env_entries;       /* maximum variables in the child env   */
    uint32_t max_env_bytes;         /* maximum bytes of "NAME=VALUE\0" data */
    uint32_t max_value_bytes;       /* maximum length of a single value     */
    uint32_t max_allow_entries;     /* maximum allowlist entries            */
    uint32_t trace_capacity;        /* retained decision-trace records      */
    bool     case_insensitive_allowlist; /* ASCII case-insensitive names     */
    bool     journal_enabled;       /* persist trace to disk as NDJSON      */
    bool     sync_on_write;         /* fsync each journal record            */
    char     journal_path[WUBU_OS_ENV_PATH_MAX];
} WuBuOSEnvSanitizeCfg;

/* ==========================================================================
 * Allowlist specification
 * ========================================================================== */

typedef struct {
    const char *name;   /* exact variable name, no '=' or wildcards         */
    const char *value;  /* NULL: copy inherited value; non-NULL: override   */
    bool        required; /* fail the build if neither inherited nor override */
} WuBuOSEnvAllowEntry;

typedef struct {
    const WuBuOSEnvAllowEntry *entries;
    uint32_t count;
} WuBuOSEnvAllowlist;

/* ==========================================================================
 * Built child environment
 * ========================================================================== */

typedef struct {
    char   **envp;     /* NULL-terminated array of "NAME=VALUE" strings      */
    uint32_t count;    /* number of variables (excluding the NULL sentinel)   */
    uint32_t bytes;    /* total bytes of all strings including NULs           */
    uint64_t digest;   /* deterministic FNV-1a digest of the child env        */
} WuBuOSEnvChild;

/* ==========================================================================
 * Deterministic decision trace
 * ========================================================================== */

typedef enum {
    WUBU_OS_ENV_DECISION_COPIED            = 0, /* inherited value copied    */
    WUBU_OS_ENV_DECISION_OVERRIDDEN        = 1, /* caller override emitted   */
    WUBU_OS_ENV_DECISION_DROP_NOT_ALLOWED  = 2, /* not in allowlist          */
    WUBU_OS_ENV_DECISION_DROP_LOADER       = 3, /* loader/exec injection     */
    WUBU_OS_ENV_DECISION_DROP_SECRET       = 4, /* credential-like name      */
    WUBU_OS_ENV_DECISION_DROP_INVALID      = 5, /* malformed entry           */
    WUBU_OS_ENV_DECISION_DROP_DUPLICATE    = 6, /* duplicate inherited name  */
    WUBU_OS_ENV_DECISION_ABSENT_REQUIRED   = 7  /* required entry missing    */
} WuBuOSEnvDecisionKind;

typedef struct {
    uint64_t seq;                            /* monotonic decision sequence */
    char     name[WUBU_OS_ENV_NAME_MAX];     /* variable name (never value) */
    uint8_t  decision;                       /* WuBuOSEnvDecisionKind       */
    uint8_t  allowed;                        /* 1 if emitted to the child   */
    uint32_t value_bytes;                    /* emitted value length (0 drop) */
    uint64_t value_digest;                   /* emitted value digest (0 drop) */
} WuBuOSEnvDecision;

typedef struct {
    uint64_t inherited_seen;
    uint64_t inherited_invalid;
    uint64_t inherited_duplicates;
    uint64_t inherited_secret_dropped;
    uint64_t loader_variables_dropped;
    uint64_t non_allowlisted_dropped;
    uint64_t allowlisted_copied;
    uint64_t allowlisted_overridden;
    uint64_t emitted_entries;
    uint64_t emitted_bytes;
    uint64_t verify_calls;
    uint64_t verify_failures;
    uint64_t journal_records;
    uint64_t journal_dropped;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSEnvSanitizeStats;

/* Owned allowlist entry (internal representation). */
typedef struct {
    char     name[WUBU_OS_ENV_NAME_MAX];
    char    *value;    /* NULL unless caller supplied an override           */
    bool     required;
} WuBuOSEnvAllowEntryOwned;

typedef struct {
    WuBuOSEnvSanitizeCfg cfg;
    WuBuOSEnvAllowEntryOwned *allow;
    uint32_t allow_count;
    uint64_t seq;
    WuBuOSEnvDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t chain_digest;
    int      journal_fd;
    WuBuOSEnvSanitizeStats stats;
    bool     ready;
} WuBuOSEnvSanitizeEngine;

/* ==========================================================================
 * Config, classification and allowlist validation
 * ========================================================================== */

void wubu_os_env_sanitize_default_cfg(WuBuOSEnvSanitizeCfg *cfg);
int  wubu_os_env_sanitize_validate_cfg(const WuBuOSEnvSanitizeCfg *cfg);

/* True when the name must never reach a child (loader / shell / interpreter
 * execution-influence, or credential-like).  NULL is treated as forbidden. */
bool wubu_os_env_name_is_loader(const char *name);
bool wubu_os_env_name_is_secret(const char *name);
bool wubu_os_env_name_is_forbidden(const char *name);

const char *wubu_os_env_decision_name(uint8_t decision);

/* Validate an allowlist: exact names, no duplicates, and no forbidden names.
 * A forbidden allowlist entry is rejected fail-closed (WUBU_OS_ENV_EFORBIDDEN). */
int  wubu_os_env_sanitize_allowlist_validate(const WuBuOSEnvAllowlist *spec,
                                             const WuBuOSEnvSanitizeCfg *cfg);

/* ==========================================================================
 * Engine lifecycle and environment builds
 * ========================================================================== */

int  wubu_os_env_sanitize_init(WuBuOSEnvSanitizeEngine *engine,
                               const WuBuOSEnvAllowlist *spec,
                               const WuBuOSEnvSanitizeCfg *cfg);
void wubu_os_env_sanitize_destroy(WuBuOSEnvSanitizeEngine *engine);

/* Build a child environment from an explicit inherited array (tests, replay)
 * or from the process environ.  On any error the output is zeroed/empty. */
int  wubu_os_env_sanitize_build_from(WuBuOSEnvSanitizeEngine *engine,
                                     char *const *inherited_env,
                                     WuBuOSEnvChild *out);
int  wubu_os_env_sanitize_build(WuBuOSEnvSanitizeEngine *engine,
                                WuBuOSEnvChild *out);
void wubu_os_env_sanitize_child_free(WuBuOSEnvChild *child);

/* Fail-closed verification of a built child env: every entry must be
 * allowlisted, non-forbidden, unique, and within bounds; every required
 * allowlist entry must be present. */
int  wubu_os_env_sanitize_verify(WuBuOSEnvSanitizeEngine *engine,
                                 const WuBuOSEnvChild *child);

/* Build, verify, then execve() the child.  Never returns on success; returns
 * WUBU_OS_ENV_EEXEC (with errno preserved) if execve fails, or the fail-closed
 * sanitization error before exec. */
int  wubu_os_env_sanitize_execve(WuBuOSEnvSanitizeEngine *engine,
                                 const char *path,
                                 char *const argv[]);

/* ==========================================================================
 * Trace introspection
 * ========================================================================== */

const WuBuOSEnvDecision *
     wubu_os_env_sanitize_trace_get(const WuBuOSEnvSanitizeEngine *engine,
                                    uint32_t index);
uint32_t wubu_os_env_sanitize_trace_count(const WuBuOSEnvSanitizeEngine *engine);
uint64_t wubu_os_env_sanitize_trace_digest(const WuBuOSEnvSanitizeEngine *engine);
void wubu_os_env_sanitize_stats(const WuBuOSEnvSanitizeEngine *engine,
                                WuBuOSEnvSanitizeStats *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_ENV_SANITIZE_H */

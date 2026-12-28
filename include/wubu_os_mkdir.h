/*
 * wubu_os_mkdir.h -- Harness-mediated directory creation policy for WuBuOS.
 *
 * Directory creation is anchored to the caller's allowed view: a relative
 * path is walked component-by-component from a pinned root directory
 * descriptor with O_NOFOLLOW, then the leaf is created with mkdirat(2).  The
 * requested mode must stay within the configured harness ceiling and must not
 * carry setuid, setgid or world-writable bits; the created directory's actual
 * mode is re-checked after creation (setgid parents can widen inheritance) and
 * rolled back fail-closed when it violates policy.
 *
 * Every allow/deny decision is appended to a deterministic, chained decision
 * trace (and optional NDJSON journal) usable later as a wizard-training
 * signal.  This module deliberately owns only directory creation: file
 * creation mode, temporary-file creation, unlink policy and namespaces remain
 * with their existing owners.
 *
 * Nothing about the view root, mode ceiling, forbidden bits, trace capacity
 * or journal destination is compiled into the module; all of it comes from
 * WuBuOSMkdirConfig.
 */
#ifndef WUBU_OS_MKDIR_H
#define WUBU_OS_MKDIR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_MKDIR_PATH_MAX        1024u
#define WUBU_OS_MKDIR_VIEW_ID_MAX     64u
#define WUBU_OS_MKDIR_TRACE_MAX_CAP   4096u

/* Permission-bit masks expressed explicitly (no <sys/stat.h> in the header). */
#define WUBU_OS_MKDIR_MODE_SETUID     04000u
#define WUBU_OS_MKDIR_MODE_SETGID     02000u
#define WUBU_OS_MKDIR_MODE_STICKY     01000u
#define WUBU_OS_MKDIR_MODE_WORLD_WRITE 0002u
#define WUBU_OS_MKDIR_MODE_PERM_MASK  07777u

/* Policy-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_MKDIR_OK         0
#define WUBU_OS_MKDIR_EINVAL     (-1)
#define WUBU_OS_MKDIR_EIO        (-2)
#define WUBU_OS_MKDIR_ENOMEM     (-3)
#define WUBU_OS_MKDIR_EOUTSIDE   (-4)
#define WUBU_OS_MKDIR_ESYMLINK   (-5)
#define WUBU_OS_MKDIR_EMODE      (-6)
#define WUBU_OS_MKDIR_EEXIST     (-7)
#define WUBU_OS_MKDIR_ESYSTEM    (-8)
#define WUBU_OS_MKDIR_ENOTREADY  (-9)

typedef enum {
    WUBU_OS_MKDIR_VERDICT_DENY  = 0,
    WUBU_OS_MKDIR_VERDICT_ALLOW = 1
} WuBuOSMkdirVerdict;

typedef enum {
    WUBU_OS_MKDIR_REASON_CREATED = 0,
    WUBU_OS_MKDIR_REASON_EXISTING = 1,
    WUBU_OS_MKDIR_REASON_INVALID_PATH = 2,
    WUBU_OS_MKDIR_REASON_OUTSIDE_VIEW = 3,
    WUBU_OS_MKDIR_REASON_SYMLINK_ESCAPE = 4,
    WUBU_OS_MKDIR_REASON_FORBIDDEN_MODE = 5,
    WUBU_OS_MKDIR_REASON_MODE_CEILING = 6,
    WUBU_OS_MKDIR_REASON_ALREADY_EXISTS = 7,
    WUBU_OS_MKDIR_REASON_INHERITED_MODE = 8,
    WUBU_OS_MKDIR_REASON_SYSTEM_ERROR = 9,
    WUBU_OS_MKDIR_REASON_NOT_READY = 10,
    WUBU_OS_MKDIR_REASON_COUNT = 11
} WuBuOSMkdirReason;

typedef struct {
    /* Root of the caller's allowed view; must resolve to a directory. */
    char     view_root[WUBU_OS_MKDIR_PATH_MAX];
    /* Trace identity of the view (task/lane label); copied into decisions. */
    char     view_id[WUBU_OS_MKDIR_VIEW_ID_MAX];
    /* Harness mode ceiling: every requested/actual bit must be inside it. */
    uint32_t mode_ceiling;
    /* Bits that are never allowed regardless of the ceiling. */
    uint32_t forbidden_mode_bits;
    /* Bound on retained decision records (ring buffer). */
    uint32_t trace_capacity;
    /* Whether an existing directory inside the view is allowed as a no-op. */
    bool     allow_existing;
    /* Optional NDJSON decision journal. */
    char     journal_path[WUBU_OS_MKDIR_PATH_MAX];
    bool     journal_enabled;
    bool     sync_on_write;
} WuBuOSMkdirConfig;

typedef struct {
    uint64_t seq;
    uint32_t requested_mode;
    uint32_t effective_mode;
    uint8_t  verdict;
    uint8_t  reason;
    bool     existed;
    uint64_t digest;
    char     view_id[WUBU_OS_MKDIR_VIEW_ID_MAX];
    char     path[WUBU_OS_MKDIR_PATH_MAX];
} WuBuOSMkdirDecision;

typedef struct {
    uint64_t attempts;
    uint64_t allowed;
    uint64_t denied;
    uint64_t created;
    uint64_t existing_allowed;
    uint64_t outside_denied;
    uint64_t symlink_escape_denied;
    uint64_t forbidden_mode_denied;
    uint64_t ceiling_denied;
    uint64_t invalid_path_denied;
    uint64_t exists_denied;
    uint64_t inherited_mode_denied;
    uint64_t system_errors;
    uint64_t not_ready_denied;
    uint64_t trace_records;
    uint64_t journal_records;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSMkdirStats;

typedef struct {
    WuBuOSMkdirConfig cfg;
    char     view_real[WUBU_OS_MKDIR_PATH_MAX];
    int      root_fd;
    uint64_t seq;
    WuBuOSMkdirDecision *trace;
    uint32_t trace_capacity;
    uint32_t trace_count;
    uint32_t trace_head;
    uint64_t chain_digest;
    int      journal_fd;
    WuBuOSMkdirStats stats;
    bool     ready;
} WuBuOSMkdirPolicy;

typedef struct {
    uint64_t outside_mkdir_attempts;
    uint64_t outside_mkdir_accept_count;
    uint64_t symlink_escape_attempts;
    uint64_t symlink_escape_mkdir_accept_count;
    uint64_t forbidden_mode_attempts;
    uint64_t forbidden_mode_accept_count;
    uint64_t allowed_inside_count;
    uint64_t trace_records;
    uint64_t trace_digest;
    uint64_t determinism_diffs;
    uint64_t contract_cases_passed;
    uint64_t contract_cases_total;
    bool     all_passed;
} WuBuOSMkdirContractReport;

void wubu_os_mkdir_default_cfg(WuBuOSMkdirConfig *cfg);
int  wubu_os_mkdir_validate_cfg(const WuBuOSMkdirConfig *cfg);
int  wubu_os_mkdir_init(WuBuOSMkdirPolicy *policy,
                        const WuBuOSMkdirConfig *cfg);
void wubu_os_mkdir_destroy(WuBuOSMkdirPolicy *policy);

/* Attempt to create `path` (relative to the view root) with `mode`.
 * Any outcome other than WUBU_OS_MKDIR_OK is a fail-closed denial. */
int  wubu_os_mkdir(WuBuOSMkdirPolicy *policy, const char *path,
                   uint32_t mode, uint32_t *out_effective_mode);

const WuBuOSMkdirDecision *
     wubu_os_mkdir_trace_get(const WuBuOSMkdirPolicy *policy, uint32_t index);
uint32_t wubu_os_mkdir_trace_count(const WuBuOSMkdirPolicy *policy);
uint64_t wubu_os_mkdir_trace_digest(const WuBuOSMkdirPolicy *policy);
void wubu_os_mkdir_stats(const WuBuOSMkdirPolicy *policy,
                         WuBuOSMkdirStats *out);
int  wubu_os_mkdir_status_json(FILE *f, const WuBuOSMkdirPolicy *policy);

int  wubu_os_mkdir_run_contract(const char *base_dir,
                                WuBuOSMkdirContractReport *out);

const char *wubu_os_mkdir_verdict_name(uint8_t verdict);
const char *wubu_os_mkdir_reason_name(uint8_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_MKDIR_H */
/*
 * wubu_os_create_mode.h -- Harness-controlled file-creation mode policy for
 *                          WuBuOS agents.
 *
 * Every file an agent task creates is resolved against a harness-owned mode
 * ceiling.  The agent's request can only narrow that ceiling, never widen it.
 * Any creation or later mode change that carries setuid, setgid or a
 * world-writable bit fails closed.  Each allow/deny decision is recorded in an
 * ordered, chained trace that can be replayed as a wizard-training signal.
 *
 * The module is a pure policy layer: it does not reimplement the stepwise
 * permission engine, the permission monitor, the restricted file view or
 * temporary-file creation.  Everything policy-shaped is carried in
 * WuBuOSCreateModeCfg.
 */
#ifndef WUBU_OS_CREATE_MODE_H
#define WUBU_OS_CREATE_MODE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_CREATE_MODE_PATH_MAX  512u
#define WUBU_OS_CREATE_MODE_LABEL_MAX 64u

/* POSIX mode bits (octal values, portable across the C11 build). */
#define WUBU_OS_CREATE_MODE_STICKY_BIT  01000u
#define WUBU_OS_CREATE_MODE_SETGID_BIT  02000u
#define WUBU_OS_CREATE_MODE_SETUID_BIT  04000u
#define WUBU_OS_CREATE_MODE_WORLD_WRITE 00002u
#define WUBU_OS_CREATE_MODE_PERM_MASK   07777u

/* Any creation or change mode carrying one of these bits fails closed. */
#define WUBU_OS_CREATE_MODE_FORBIDDEN_MASK \
    (WUBU_OS_CREATE_MODE_SETUID_BIT | WUBU_OS_CREATE_MODE_SETGID_BIT | \
     WUBU_OS_CREATE_MODE_WORLD_WRITE)

/* Engine-layer status codes (negative, disjoint from kernel errno). */
#define WUBU_OS_CREATE_MODE_OK          0
#define WUBU_OS_CREATE_MODE_EINVAL      (-30)
#define WUBU_OS_CREATE_MODE_EDENIED     (-31)
#define WUBU_OS_CREATE_MODE_EWIDEN      (-32)
#define WUBU_OS_CREATE_MODE_EFORBIDDEN  (-33)
#define WUBU_OS_CREATE_MODE_EBOUND      (-34)
#define WUBU_OS_CREATE_MODE_EIO         (-35)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t harness_mode;     /* mode ceiling; no forbidden bits allowed     */
    uint32_t trace_capacity;   /* retained decision-trace records             */
    char     journal_path[WUBU_OS_CREATE_MODE_PATH_MAX]; /* optional NDJSON */
    bool     journal_enabled;  /* append decisions to journal_path            */
    bool     sync_on_write;    /* fsync each decision record                  */
} WuBuOSCreateModeCfg;

/* ==========================================================================
 * Decision records
 * ========================================================================== */

typedef enum {
    WUBU_OS_CREATE_MODE_OP_CREATE = 0,
    WUBU_OS_CREATE_MODE_OP_CHANGE = 1
} WuBuOSCreateModeOp;

typedef enum {
    WUBU_OS_CREATE_MODE_VERDICT_DENY  = 0,
    WUBU_OS_CREATE_MODE_VERDICT_ALLOW = 1
} WuBuOSCreateModeVerdict;

typedef enum {
    WUBU_OS_CREATE_MODE_REASON_EXACT            = 0,
    WUBU_OS_CREATE_MODE_REASON_CLAMPED          = 1,
    WUBU_OS_CREATE_MODE_REASON_SETID_FORBIDDEN  = 2,
    WUBU_OS_CREATE_MODE_REASON_WORLD_WRITABLE   = 3,
    WUBU_OS_CREATE_MODE_REASON_CHANGE_ALLOWED   = 4,
    WUBU_OS_CREATE_MODE_REASON_CHANGE_WIDEN     = 5,
    WUBU_OS_CREATE_MODE_REASON_CHANGE_SETID     = 6,
    WUBU_OS_CREATE_MODE_REASON_CHANGE_WORLD     = 7,
    WUBU_OS_CREATE_MODE_REASON_INVALID          = 8
} WuBuOSCreateModeReason;

typedef struct {
    uint64_t seq;
    uint8_t  op;
    uint8_t  verdict;
    uint8_t  reason;
    uint32_t requested_mode;
    uint32_t effective_mode;
    uint32_t current_mode;
    char     label[WUBU_OS_CREATE_MODE_LABEL_MAX];
} WuBuOSCreateModeDecision;

typedef struct {
    uint64_t checks;
    uint64_t allowed;
    uint64_t denied;
    uint64_t setid_denied;
    uint64_t world_writable_denied;
    uint64_t widen_denied;
    uint64_t clamped;
    uint64_t files_created;
    uint64_t journal_records;
    uint64_t journal_dropped;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSCreateModeStats;

typedef struct {
    WuBuOSCreateModeCfg cfg;
    WuBuOSCreateModeDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t seq;
    uint64_t chain_digest;
    int journal_fd;
    WuBuOSCreateModeStats stats;
    bool ready;
} WuBuOSCreateModeEngine;

/* ==========================================================================
 * Lifecycle
 * ========================================================================== */

void wubu_os_create_mode_default_cfg(WuBuOSCreateModeCfg *cfg);
int  wubu_os_create_mode_validate_cfg(const WuBuOSCreateModeCfg *cfg);
int  wubu_os_create_mode_init(WuBuOSCreateModeEngine *engine,
                              const WuBuOSCreateModeCfg *cfg);
void wubu_os_create_mode_destroy(WuBuOSCreateModeEngine *engine);

/* ==========================================================================
 * Policy
 * ========================================================================== */

/* Resolve a requested creation mode against the harness ceiling.  On allow,
 * *effective_out holds requested & harness_mode (never wider than the
 * harness).  Setuid, setgid and world-writable requests fail closed. */
int wubu_os_create_mode_resolve(WuBuOSCreateModeEngine *engine,
                                uint32_t requested_mode,
                                const char *label,
                                uint32_t *effective_out,
                                WuBuOSCreateModeDecision *out);

/* Create a brand-new regular file with the resolved harness-controlled mode
 * (O_CREAT|O_EXCL|O_NOFOLLOW).  Refuses to overwrite, follow symlinks, or
 * leave forbidden bits behind. */
int wubu_os_create_mode_create_file(WuBuOSCreateModeEngine *engine,
                                    const char *path,
                                    uint32_t requested_mode,
                                    const char *label,
                                    WuBuOSCreateModeDecision *out);

/* Validate a later mode change.  Any widening and any setuid/setgid/
 * world-writable bit fails closed. */
int wubu_os_create_mode_authorize_change(WuBuOSCreateModeEngine *engine,
                                         uint32_t current_mode,
                                         uint32_t requested_mode,
                                         const char *label,
                                         WuBuOSCreateModeDecision *out);

/* Authorize and apply a later mode change to an open descriptor. */
int wubu_os_create_mode_apply_change(WuBuOSCreateModeEngine *engine,
                                     int fd,
                                     uint32_t current_mode,
                                     uint32_t requested_mode,
                                     const char *label,
                                     WuBuOSCreateModeDecision *out);

/* ==========================================================================
 * Introspection
 * ========================================================================== */

const WuBuOSCreateModeDecision *
     wubu_os_create_mode_trace_get(const WuBuOSCreateModeEngine *engine,
                                   uint32_t index);
uint32_t wubu_os_create_mode_trace_count(const WuBuOSCreateModeEngine *engine);
uint64_t wubu_os_create_mode_trace_digest(const WuBuOSCreateModeEngine *engine);
void wubu_os_create_mode_stats(const WuBuOSCreateModeEngine *engine,
                               WuBuOSCreateModeStats *out);
const char *wubu_os_create_mode_reason_name(uint8_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_CREATE_MODE_H */
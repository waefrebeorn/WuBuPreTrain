/*
 * wubu_os_chmod.h -- Permission-change policy for WuBuOS chmod/fchmod
 *                    mediation.
 *
 * A task may change a file's mode only when the resolved target is inside its
 * own allowed view, the requested mode does not widen the current mode, and
 * the requested mode stays within the harness ceiling and never adds setuid,
 * setgid, or world-writable bits.  Every check is recorded in a deterministic,
 * ordered decision trace usable later as a wizard-training signal.
 *
 * The allowed roots, ceiling, forbidden-bit mask, trace capacity and journal
 * path all come from WuBuOSChmodCfg.  No manifold or model constants live in
 * this module.
 */
#ifndef WUBU_OS_CHMOD_H
#define WUBU_OS_CHMOD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_CHMOD_PATH_MAX     1024u
#define WUBU_OS_CHMOD_MAX_ROOTS    16u

/* POSIX permission-bit masks (ported here so the public header stays ISO C11). */
#define WUBU_OS_CHMOD_PERM_MASK       07777u
#define WUBU_OS_CHMOD_BIT_SETUID      04000u
#define WUBU_OS_CHMOD_BIT_SETGID      02000u
#define WUBU_OS_CHMOD_BIT_STICKY      01000u
#define WUBU_OS_CHMOD_BIT_WORLD_WRITE 00002u

/* Engine-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_CHMOD_OK       0
#define WUBU_OS_CHMOD_EINVAL   (-40)
#define WUBU_OS_CHMOD_EDENIED  (-41)
#define WUBU_OS_CHMOD_EBOUND   (-42)
#define WUBU_OS_CHMOD_EIO      (-43)
#define WUBU_OS_CHMOD_ERESOLVE (-44)
#define WUBU_OS_CHMOD_EJOURNAL (-45)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t ceiling_mode;      /* maximum permission mask the harness allows */
    uint32_t forbidden_bits;    /* mode bits that must never be requested     */
    uint32_t root_count;        /* number of allowed view roots               */
    char     roots[WUBU_OS_CHMOD_MAX_ROOTS][WUBU_OS_CHMOD_PATH_MAX];
    uint32_t trace_capacity;    /* retained in-memory decision-trace records  */
    bool     journal_enabled;   /* persist decision trace as NDJSON           */
    bool     sync_on_write;     /* fsync each decision record                 */
    char     journal_path[WUBU_OS_CHMOD_PATH_MAX];
} WuBuOSChmodCfg;

/* ==========================================================================
 * Requests, verdicts and decision records
 * ========================================================================== */

typedef enum {
    WUBU_OS_CHMOD_OP_PATH = 0, /* chmod(path, mode) */
    WUBU_OS_CHMOD_OP_FD   = 1  /* fchmod(fd, mode)  */
} WuBuOSChmodOp;

typedef enum {
    WUBU_OS_CHMOD_VERDICT_DENY  = 0,
    WUBU_OS_CHMOD_VERDICT_ALLOW = 1
} WuBuOSChmodVerdict;

typedef enum {
    WUBU_OS_CHMOD_REASON_ALLOWED       = 0,
    WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW  = 1,
    WUBU_OS_CHMOD_REASON_WIDENING      = 2,
    WUBU_OS_CHMOD_REASON_CEILING       = 3,
    WUBU_OS_CHMOD_REASON_FORBIDDEN_BIT = 4,
    WUBU_OS_CHMOD_REASON_INVALID       = 5,
    WUBU_OS_CHMOD_REASON_UNRESOLVABLE  = 6,
    WUBU_OS_CHMOD_REASON_JOURNAL       = 7
} WuBuOSChmodReason;

typedef struct {
    WuBuOSChmodOp op;
    const char   *path;          /* OP_PATH target; optional OP_FD path hint */
    int           fd;            /* OP_FD descriptor                         */
    uint32_t      requested_mode;/* permission bits to apply                 */
} WuBuOSChmodRequest;

typedef struct {
    uint64_t seq;                /* monotonic decision sequence              */
    uint8_t  op;                 /* WuBuOSChmodOp                            */
    uint8_t  verdict;            /* WuBuOSChmodVerdict                       */
    uint8_t  reason;             /* WuBuOSChmodReason                        */
    int32_t  root_index;         /* matched allowed root, -1 if none         */
    uint32_t current_mode;       /* mode observed at decision time           */
    uint32_t requested_mode;
    uint32_t ceiling_mode;
    uint32_t forbidden_bits;
    uint64_t path_digest;        /* FNV-1a of the resolved path              */
    uint64_t chain_digest;       /* digest after appending this record       */
} WuBuOSChmodDecision;

typedef struct {
    uint64_t checks;
    uint64_t allowed;
    uint64_t denied;
    uint64_t outside_view_denied;
    uint64_t widening_denied;
    uint64_t ceiling_denied;
    uint64_t forbidden_bit_denied;
    uint64_t invalid_denied;
    uint64_t unresolvable_denied;
    uint64_t journal_records;
    uint64_t journal_dropped;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSChmodStats;

typedef struct {
    WuBuOSChmodCfg cfg;
    char     root_real[WUBU_OS_CHMOD_MAX_ROOTS][WUBU_OS_CHMOD_PATH_MAX];
    uint32_t root_count;
    WuBuOSChmodDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t seq;
    uint64_t chain_digest;
    int      journal_fd;
    WuBuOSChmodStats stats;
    bool     ready;
} WuBuOSChmodEngine;

/* ==========================================================================
 * Configuration, lifecycle and policy
 * ========================================================================== */

void wubu_os_chmod_default_cfg(WuBuOSChmodCfg *cfg);
int  wubu_os_chmod_validate_cfg(const WuBuOSChmodCfg *cfg);
int  wubu_os_chmod_init(WuBuOSChmodEngine *engine, const WuBuOSChmodCfg *cfg);
void wubu_os_chmod_destroy(WuBuOSChmodEngine *engine);

/* Evaluate the mode-change policy and append a deterministic decision record.
 * This never mutates the filesystem. */
int  wubu_os_chmod_evaluate(WuBuOSChmodEngine *engine,
                            const WuBuOSChmodRequest *req,
                            WuBuOSChmodDecision *out);

/* Evaluate and, only when allowed, apply chmod(2)/fchmod(2). */
int  wubu_os_chmod_mediate(WuBuOSChmodEngine *engine,
                           const WuBuOSChmodRequest *req,
                           WuBuOSChmodDecision *out);

/* ==========================================================================
 * Introspection
 * ========================================================================== */

const WuBuOSChmodDecision *
     wubu_os_chmod_trace_get(const WuBuOSChmodEngine *engine, uint32_t index);
uint32_t wubu_os_chmod_trace_count(const WuBuOSChmodEngine *engine);
uint64_t wubu_os_chmod_trace_digest(const WuBuOSChmodEngine *engine);
void wubu_os_chmod_stats(const WuBuOSChmodEngine *engine, WuBuOSChmodStats *out);
int  wubu_os_chmod_status_json(FILE *f, const WuBuOSChmodEngine *engine);

const char *wubu_os_chmod_reason_name(uint8_t reason);
const char *wubu_os_chmod_op_name(uint8_t op);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_CHMOD_H */

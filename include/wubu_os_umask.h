/*
 * wubu_os_umask.h -- Creation-mode ceiling with task umask applied for WuBuOS.
 *
 * A WuBuOS agent task may create a file or directory only with mode bits that
 * are a subset of its configured ceiling after the task umask is applied.
 * POSIX clears umask bits from the requested mode (open(2), mkdir(2)); this
 * module computes that effective mode, then fails closed when any remaining
 * bit (group/other write, setuid, setgid, sticky, or any other unapproved
 * permission bit) lies outside the ceiling.  Out-of-range mode values also
 * fail closed instead of being truncated.
 *
 * Every decision is recorded in an ordered, chained trace (with optional
 * NDJSON journaling) usable later as a wizard-training trace.  Nothing is
 * compiled into the policy: umask, ceiling, trace capacity and journal path
 * are carried by WuBuOSUmaskCfg.
 */
#ifndef WUBU_OS_UMASK_H
#define WUBU_OS_UMASK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_UMASK_PATH_MAX 512u

/* POSIX mode layout: 07777 covers special + permission bits. */
#define WUBU_OS_UMASK_PERM_MASK 00777u
#define WUBU_OS_UMASK_MODE_MASK 07777u

/* Engine-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_UMASK_OK      0
#define WUBU_OS_UMASK_EINVAL  (-30)
#define WUBU_OS_UMASK_ERANGE  (-31)
#define WUBU_OS_UMASK_EDENIED (-32)
#define WUBU_OS_UMASK_EJOURNAL (-33)
#define WUBU_OS_UMASK_EBOUND  (-34)

/* Creation kinds (recorded in traces, validated fail-closed). */
#define WUBU_OS_UMASK_KIND_FILE 0u
#define WUBU_OS_UMASK_KIND_DIR  1u

/* Offending-bit categories (bitmask over WUBU_OS_UMASK_CAT_*). */
#define WUBU_OS_UMASK_CAT_GROUP_WRITE (1u << 0)
#define WUBU_OS_UMASK_CAT_OTHER_WRITE (1u << 1)
#define WUBU_OS_UMASK_CAT_SETUID      (1u << 2)
#define WUBU_OS_UMASK_CAT_SETGID      (1u << 3)
#define WUBU_OS_UMASK_CAT_STICKY      (1u << 4)
#define WUBU_OS_UMASK_CAT_PERMISSION  (1u << 5)
#define WUBU_OS_UMASK_CAT_OUT_OF_RANGE (1u << 6)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t umask_bits;       /* task umask; only permission bits allowed  */
    uint32_t ceiling_bits;     /* allowed ceiling; special bits are opt-in  */
    uint32_t journal_capacity; /* retained decision-trace records           */
    char     journal_path[WUBU_OS_UMASK_PATH_MAX]; /* optional NDJSON       */
    bool     journal_enabled;  /* persist decision trace to disk            */
    bool     sync_on_write;    /* fsync each decision record                */
} WuBuOSUmaskCfg;

/* ==========================================================================
 * Decision records
 * ========================================================================== */

typedef enum {
    WUBU_OS_UMASK_VERDICT_DENY  = 0,
    WUBU_OS_UMASK_VERDICT_ALLOW = 1
} WuBuOSUmaskVerdict;

typedef enum {
    WUBU_OS_UMASK_REASON_ALLOWED     = 0,
    WUBU_OS_UMASK_REASON_GROUP_WRITE = 1,
    WUBU_OS_UMASK_REASON_OTHER_WRITE = 2,
    WUBU_OS_UMASK_REASON_SETUID      = 3,
    WUBU_OS_UMASK_REASON_SETGID      = 4,
    WUBU_OS_UMASK_REASON_STICKY      = 5,
    WUBU_OS_UMASK_REASON_PERMISSION  = 6,
    WUBU_OS_UMASK_REASON_OUT_OF_RANGE = 7,
    WUBU_OS_UMASK_REASON_INVALID_KIND = 8
} WuBuOSUmaskReason;

typedef struct {
    uint64_t seq;             /* monotonic decision sequence              */
    uint32_t kind;            /* WUBU_OS_UMASK_KIND_*                     */
    uint32_t requested_mode;  /* mode argument passed to create           */
    uint32_t umask_bits;      /* task umask applied                       */
    uint32_t ceiling_bits;    /* allowed ceiling                          */
    uint32_t effective_mode;  /* requested & ~umask (0 when invalid)      */
    uint32_t masked_bits;     /* requested & umask (bits cleared)         */
    uint32_t offending_bits;  /* bits outside ceiling, or out-of-range    */
    uint32_t categories;      /* WUBU_OS_UMASK_CAT_* bitmask              */
    uint8_t  verdict;         /* WuBuOSUmaskVerdict                       */
    uint8_t  reason;          /* WuBuOSUmaskReason                        */
} WuBuOSUmaskDecision;

typedef struct {
    uint64_t decisions;
    uint64_t allowed;
    uint64_t denied;
    uint64_t group_write_denied;
    uint64_t other_write_denied;
    uint64_t setuid_denied;
    uint64_t setgid_denied;
    uint64_t sticky_denied;
    uint64_t permission_denied;
    uint64_t out_of_range_rejected;
    uint64_t invalid_kind_rejected;
    uint64_t masked_creates;
    uint64_t journal_records;
    uint64_t journal_dropped;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSUmaskStats;

typedef struct {
    WuBuOSUmaskCfg cfg;
    uint64_t seq;
    WuBuOSUmaskDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t chain_digest;
    int journal_fd;
    WuBuOSUmaskStats stats;
    bool ready;
} WuBuOSUmaskEngine;

/* ==========================================================================
 * Config and lifecycle
 * ========================================================================== */

void wubu_os_umask_default_cfg(WuBuOSUmaskCfg *cfg);
int  wubu_os_umask_validate_cfg(const WuBuOSUmaskCfg *cfg);

int  wubu_os_umask_init(WuBuOSUmaskEngine *engine,
                        const WuBuOSUmaskCfg *cfg);
void wubu_os_umask_destroy(WuBuOSUmaskEngine *engine);

/* ==========================================================================
 * Policy evaluation
 * ========================================================================== */

/* Pure evaluation: no engine state, no trace.  Returns WUBU_OS_UMASK_OK when
 * the post-umask mode is inside the ceiling; every other outcome fails
 * closed (EDENIED for a ceiling violation, ERANGE for an out-of-range mode,
 * EINVAL for an invalid kind or null argument). */
int wubu_os_umask_evaluate(const WuBuOSUmaskCfg *cfg, uint32_t kind,
                           uint32_t requested_mode,
                           WuBuOSUmaskDecision *out);

/* Stateful evaluation: evaluates, assigns a monotonic sequence number,
 * appends to the bounded trace, chains the digest, and journals when
 * enabled.  Returns the evaluation status, or EJOURNAL if persistence fails. */
int wubu_os_umask_decide(WuBuOSUmaskEngine *engine, uint32_t kind,
                         uint32_t requested_mode, WuBuOSUmaskDecision *out);

/* Convenience wrapper returning the effective mode bits to hand to
 * open()/mkdir() only when the create is allowed. */
int wubu_os_umask_effective_mode(const WuBuOSUmaskCfg *cfg, uint32_t kind,
                                 uint32_t requested_mode,
                                 uint32_t *effective_out);

const WuBuOSUmaskDecision *
     wubu_os_umask_trace_get(const WuBuOSUmaskEngine *engine, uint32_t index);
uint32_t wubu_os_umask_trace_count(const WuBuOSUmaskEngine *engine);
uint64_t wubu_os_umask_trace_digest(const WuBuOSUmaskEngine *engine);
void wubu_os_umask_stats(const WuBuOSUmaskEngine *engine,
                         WuBuOSUmaskStats *out);

const char *wubu_os_umask_reason_name(uint8_t reason);
const char *wubu_os_umask_kind_name(uint32_t kind);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_UMASK_H */
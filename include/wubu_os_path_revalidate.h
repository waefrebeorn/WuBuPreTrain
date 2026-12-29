/*
 * wubu_os_path_revalidate.h -- Use-time path revalidation for WuBuOS.
 *
 * Closes the time-of-check to time-of-use (TOCTOU) gap on filesystem paths.
 * A path allowed at check time is bound to the inode, resolved location,
 * symlink target and SHA-256 content digest observed then.  At use time the
 * path is observed again from an opened file descriptor, and the effect is
 * applied only if every bound attribute still matches.  Replaced inodes,
 * swapped symlinks, changed bytes, missing paths and tampered leases all fail
 * closed.  Every bind and revalidation decision is recorded in an ordered,
 * chained decision trace usable later as a wizard-training signal.
 *
 * The module does not implement a rooted restricted file view, a filesystem
 * journal, concurrent effect transactions or process-level mediation; it is a
 * single check/use revalidation primitive that those layers can call.
 */
#ifndef WUBU_OS_PATH_REVALIDATE_H
#define WUBU_OS_PATH_REVALIDATE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_PATH_REVALIDATE_PATH_MAX      1024u
#define WUBU_OS_PATH_REVALIDATE_TARGET_MAX    1024u
#define WUBU_OS_PATH_REVALIDATE_SHA256_BYTES  32u
#define WUBU_OS_PATH_REVALIDATE_SHA_HEX_SIZE  65u

/* Engine-layer status codes (negative, disjoint from kernel errno values). */
#define WUBU_OS_PATH_REVALIDATE_OK        0
#define WUBU_OS_PATH_REVALIDATE_EINVAL    (-1)
#define WUBU_OS_PATH_REVALIDATE_ENOENT    (-2)
#define WUBU_OS_PATH_REVALIDATE_EIO       (-3)
#define WUBU_OS_PATH_REVALIDATE_EBOUND    (-4)
#define WUBU_OS_PATH_REVALIDATE_ECHANGED  (-5)
#define WUBU_OS_PATH_REVALIDATE_ETAMPER   (-6)
#define WUBU_OS_PATH_REVALIDATE_EJOURNAL  (-7)
#define WUBU_OS_PATH_REVALIDATE_ENOTREG   (-8)
#define WUBU_OS_PATH_REVALIDATE_ECONSUMED (-9)

typedef enum {
    WUBU_OS_PATH_REVALIDATE_VERDICT_DENY  = 0,
    WUBU_OS_PATH_REVALIDATE_VERDICT_ALLOW = 1
} WuBuOSPathRevalidateVerdict;

typedef enum {
    WUBU_OS_PATH_REVALIDATE_REASON_MATCH = 0,
    WUBU_OS_PATH_REVALIDATE_REASON_UNKNOWN_LEASE = 1,
    WUBU_OS_PATH_REVALIDATE_REASON_MISSING = 2,
    WUBU_OS_PATH_REVALIDATE_REASON_NOT_REGULAR = 3,
    WUBU_OS_PATH_REVALIDATE_REASON_TYPE_CHANGED = 4,
    WUBU_OS_PATH_REVALIDATE_REASON_SYMLINK_SWAPPED = 5,
    WUBU_OS_PATH_REVALIDATE_REASON_INODE_CHANGED = 6,
    WUBU_OS_PATH_REVALIDATE_REASON_BYTES_CHANGED = 7,
    WUBU_OS_PATH_REVALIDATE_REASON_METADATA_CHANGED = 8,
    WUBU_OS_PATH_REVALIDATE_REASON_LEASE_CONSUMED = 9,
    WUBU_OS_PATH_REVALIDATE_REASON_TAMPERED = 10,
    WUBU_OS_PATH_REVALIDATE_REASON_INVALID = 11,
    WUBU_OS_PATH_REVALIDATE_REASON_IO_ERROR = 12
} WuBuOSPathRevalidateReason;

typedef enum {
    WUBU_OS_PATH_REVALIDATE_KIND_BIND = 0,
    WUBU_OS_PATH_REVALIDATE_KIND_USE = 1
} WuBuOSPathRevalidateKind;

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_leases;          /* maximum live bindings                 */
    uint32_t trace_capacity;      /* retained decision-trace records       */
    uint64_t max_digest_bytes;    /* 0 = no limit; otherwise fail bound    */
    char     journal_path[WUBU_OS_PATH_REVALIDATE_PATH_MAX]; /* NDJSON */
    bool     journal_enabled;     /* persist decisions to disk             */
    bool     sync_on_write;       /* fsync each decision record            */
    bool     single_use_leases;   /* consume a binding on first allow      */
} WuBuOSPathRevalidateCfg;

/* ==========================================================================
 * Binding observed at check time
 * ========================================================================== */

typedef struct {
    uint64_t lease_id;            /* 1-based binding id, 0 when unused     */
    uint64_t check_seq;           /* decision sequence of the bind         */
    char     path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    char     resolved_path[WUBU_OS_PATH_REVALIDATE_PATH_MAX];
    char     link_target[WUBU_OS_PATH_REVALIDATE_TARGET_MAX];
    bool     was_symlink;
    uint64_t dev;
    uint64_t ino;
    uint64_t size;
    int64_t  mtime_sec;
    int64_t  mtime_nsec;
    int64_t  ctime_sec;
    int64_t  ctime_nsec;
    uint32_t mode;
    uint8_t  digest[WUBU_OS_PATH_REVALIDATE_SHA256_BYTES];
    uint8_t  lease_digest[WUBU_OS_PATH_REVALIDATE_SHA256_BYTES];
    bool     active;
    bool     consumed;
} WuBuOSPathLease;

typedef struct {
    uint64_t seq;
    uint64_t lease_id;
    uint8_t  kind;                /* WuBuOSPathRevalidateKind              */
    uint8_t  verdict;             /* WuBuOSPathRevalidateVerdict           */
    uint8_t  reason;              /* WuBuOSPathRevalidateReason            */
    uint64_t exp_dev;
    uint64_t obs_dev;
    uint64_t exp_ino;
    uint64_t obs_ino;
    uint64_t exp_size;
    uint64_t obs_size;
    char     exp_sha[WUBU_OS_PATH_REVALIDATE_SHA_HEX_SIZE];
    char     obs_sha[WUBU_OS_PATH_REVALIDATE_SHA_HEX_SIZE];
    uint64_t chain;
} WuBuOSPathRevalidateDecision;

typedef struct {
    uint64_t binds;
    uint64_t bind_failures;
    uint64_t revalidations;
    uint64_t allowed;
    uint64_t denied;
    uint64_t swapped_inode_denied;
    uint64_t swapped_symlink_denied;
    uint64_t changed_bytes_denied;
    uint64_t missing_denied;
    uint64_t tamper_denied;
    uint64_t unknown_lease_denied;
    uint64_t consumed_denied;
    uint64_t effects_applied;
    uint64_t effects_suppressed;
    uint64_t journal_records;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSPathRevalidateStats;

typedef int (*WuBuOSPathEffectFn)(const WuBuOSPathLease *lease, void *user);

/* Effect callback that receives the read-only file descriptor opened during
 * revalidation.  The descriptor is pinned to the exact inode that was bound
 * and validated (O_NOFOLLOW, no path re-resolution), so a path swap after the
 * check cannot redirect the effect.  The engine closes the descriptor after
 * the callback returns; the callback must not close it. */
typedef int (*WuBuOSPathEffectFdFn)(const WuBuOSPathLease *lease,
                                    int fd,
                                    void *user);

typedef struct {
    WuBuOSPathRevalidateCfg cfg;
    WuBuOSPathLease *bindings;    /* owned, cfg.max_leases slots           */
    uint32_t binding_capacity;
    uint64_t next_lease_id;
    uint32_t next_binding_hint;
    WuBuOSPathRevalidateDecision *trace; /* owned ring, trace_cap slots   */
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t seq;
    uint64_t chain_digest;
    int      journal_fd;
    WuBuOSPathRevalidateStats stats;
    bool     ready;
} WuBuOSPathRevalidateEngine;

/* ==========================================================================
 * Config / lifecycle
 * ========================================================================== */

void wubu_os_path_revalidate_default_cfg(WuBuOSPathRevalidateCfg *cfg);
int  wubu_os_path_revalidate_validate_cfg(const WuBuOSPathRevalidateCfg *cfg);

int  wubu_os_path_revalidate_init(WuBuOSPathRevalidateEngine *engine,
                                  const WuBuOSPathRevalidateCfg *cfg);
void wubu_os_path_revalidate_destroy(WuBuOSPathRevalidateEngine *engine);

/* ==========================================================================
 * Check (bind) and use-time revalidation
 * ========================================================================== */

/* Observe the path and bind it to the resolved location, inode, symlink
 * target and content digest observed now.  On success a new lease is
 * returned and `out_lease` is filled when non-NULL. */
int  wubu_os_path_revalidate_bind(WuBuOSPathRevalidateEngine *engine,
                                  const char *path,
                                  WuBuOSPathLease *out_lease);

/* Revalidate the bound path at use time.  Returns WUBU_OS_PATH_REVALIDATE_OK
 * only when the inode, resolved path, symlink target and bytes all still
 * match; every other outcome is a fail-closed denial.  The decision is
 * always appended to the trace and optionally journaled. */
int  wubu_os_path_revalidate_use(WuBuOSPathRevalidateEngine *engine,
                                 uint64_t lease_id,
                                 WuBuOSPathRevalidateDecision *out);

/* Revalidate and only then apply the effect.  The effect callback is invoked
 * only on an allow decision; on any mismatch it is not called and the engine
 * records a suppressed effect.  The callback receives only the lease, so a
 * path-based effect must reopen the path and can still race the post-check
 * window; use wubu_os_path_revalidate_apply_fd for a descriptor-pinned
 * effect. */
int  wubu_os_path_revalidate_apply(WuBuOSPathRevalidateEngine *engine,
                                   uint64_t lease_id,
                                   WuBuOSPathEffectFn effect,
                                   void *user,
                                   WuBuOSPathRevalidateDecision *out);

/* Revalidate and apply the effect on the descriptor opened during
 * revalidation.  The same allow/deny decision trace is recorded; on a
 * mismatch the callback is not called and the descriptor is closed.  On an
 * allow the descriptor is valid only for the duration of the callback. */
int  wubu_os_path_revalidate_apply_fd(WuBuOSPathRevalidateEngine *engine,
                                      uint64_t lease_id,
                                      WuBuOSPathEffectFdFn effect,
                                      void *user,
                                      WuBuOSPathRevalidateDecision *out);

int  wubu_os_path_revalidate_release(WuBuOSPathRevalidateEngine *engine,
                                     uint64_t lease_id);
int  wubu_os_path_revalidate_lease_get(const WuBuOSPathRevalidateEngine *engine,
                                       uint64_t lease_id,
                                       WuBuOSPathLease *out);

/* ==========================================================================
 * Decision trace / stats
 * ========================================================================== */

const WuBuOSPathRevalidateDecision *
     wubu_os_path_revalidate_trace_get(const WuBuOSPathRevalidateEngine *engine,
                                       uint32_t index);
uint32_t wubu_os_path_revalidate_trace_count(
             const WuBuOSPathRevalidateEngine *engine);
uint64_t wubu_os_path_revalidate_trace_digest(
             const WuBuOSPathRevalidateEngine *engine);
void wubu_os_path_revalidate_stats(const WuBuOSPathRevalidateEngine *engine,
                                   WuBuOSPathRevalidateStats *out);

const char *wubu_os_path_revalidate_reason_name(uint8_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_PATH_REVALIDATE_H */
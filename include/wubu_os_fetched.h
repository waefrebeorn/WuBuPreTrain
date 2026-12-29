/*
 * wubu_os_fetched.h -- Fetched-content lifecycle for WuBuOS.
 *
 * A fetched-content record is a bounded, owner-attributed, expiring,
 * single-use piece of untrusted data.  It is never instruction authority:
 * instruction-like spans in fetched content are rejected fail-closed before
 * anything is stored, and every consumed record is wiped from the store.
 *
 * The store is independent from the effect outbox, capability delegation,
 * resume provenance, filesystem journal and stepwise permission lanes.  Every
 * bound and rule is carried by WuBuOSFetchedCfg; nothing is compiled in.
 */
#ifndef WUBU_OS_FETCHED_H
#define WUBU_OS_FETCHED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_FETCHED_OWNER_MAX   128u
#define WUBU_OS_FETCHED_SOURCE_MAX  256u

/* Status codes (negative, disjoint from kernel/agent/tool-RL codes). */
#define WUBU_OS_FETCHED_OK            0
#define WUBU_OS_FETCHED_EINVAL      (-21)
#define WUBU_OS_FETCHED_ENOMEM      (-22)
#define WUBU_OS_FETCHED_EBOUND      (-23)
#define WUBU_OS_FETCHED_EEXPIRED    (-24)
#define WUBU_OS_FETCHED_EOWNER      (-25)
#define WUBU_OS_FETCHED_EINJECTION  (-26)
#define WUBU_OS_FETCHED_ECLEARED    (-27)
#define WUBU_OS_FETCHED_EFULL       (-28)
#define WUBU_OS_FETCHED_EBUDGET     (-29)
#define WUBU_OS_FETCHED_ENOTFOUND   (-30)

typedef enum {
    WUBU_OS_FETCHED_FORMAT_TEXT = 0,
    WUBU_OS_FETCHED_FORMAT_MARKDOWN,
    WUBU_OS_FETCHED_FORMAT_HTML,
    WUBU_OS_FETCHED_FORMAT_JSON,
    WUBU_OS_FETCHED_FORMAT_BINARY,
    WUBU_OS_FETCHED_FORMAT_OTHER
} WuBuOSFetchedFormat;

typedef struct {
    uint32_t max_entries;          /* bounded live record slots               */
    size_t   max_content_bytes;    /* per-fetch content bound                 */
    size_t   max_total_bytes;      /* store-wide resident byte bound          */
    uint64_t default_ttl_ticks;    /* expiry when request ttl is zero         */
    uint64_t max_ttl_ticks;        /* upper bound on any requested ttl        */
    uint32_t owner_max_len;        /* max owner identifier bytes              */
    uint32_t source_max_len;       /* max source label bytes                  */
    const char *const *instruction_markers; /* fail-closed scan patterns     */
    size_t   instruction_marker_count;
} WuBuOSFetchedCfg;

typedef struct {
    const char *owner;             /* required, bounded owner identifier      */
    const char *source;            /* optional source label                   */
    const void *content;           /* untrusted bytes, never instructions     */
    size_t      content_len;
    uint32_t    format;            /* WuBuOSFetchedFormat                     */
    uint64_t    ttl_ticks;         /* 0 selects cfg.default_ttl_ticks         */
    uint64_t    now_tick;          /* logical clock tick at store time        */
} WuBuOSFetchedRequest;

typedef struct {
    uint64_t handle;               /* immutable one-shot record ticket        */
    uint64_t expires_at;           /* absolute logical-clock expiry           */
    uint64_t stored_at;
    size_t   bytes;
    uint32_t format;
    char     owner[WUBU_OS_FETCHED_OWNER_MAX];
    char     source[WUBU_OS_FETCHED_SOURCE_MAX];
} WuBuOSFetchedTicket;

typedef struct {
    uint64_t stored;
    uint64_t consumed;
    uint64_t oversized_rejected;
    uint64_t expired_rejected;
    uint64_t cross_owner_rejected;
    uint64_t injection_rejected;
    uint64_t budget_rejected;
    uint64_t invalid_rejected;
    uint64_t full_rejected;
    uint64_t expired_swept;
    uint64_t cleared_entries;
    uint64_t cleared_bytes;
    uint64_t live_entries;
    uint64_t live_bytes;
    uint64_t peak_live_bytes;
    uint64_t cleanup_runs;
    uint64_t rejected_total;
} WuBuOSFetchedStats;

typedef struct {
    uint64_t entries_cleared;
    uint64_t bytes_cleared;
    uint64_t live_entries_after;
    uint64_t live_bytes_after;
    bool     zeroed;
} WuBuOSFetchedCleanupReport;

typedef struct {
    bool     active;
    uint64_t handle;
    uint64_t stored_at;
    uint64_t expires_at;
    size_t   bytes;
    uint32_t format;
    char     owner[WUBU_OS_FETCHED_OWNER_MAX];
    char     source[WUBU_OS_FETCHED_SOURCE_MAX];
    unsigned char *data;
} WuBuOSFetchedEntry;

typedef struct {
    WuBuOSFetchedCfg cfg;
    WuBuOSFetchedEntry *slots;
    uint32_t slot_count;
    uint64_t next_handle;
    size_t   live_bytes;
    size_t   peak_live_bytes;
    WuBuOSFetchedStats stats;
    bool     ready;
} WuBuOSFetchedStore;

void wubu_os_fetched_default_config(WuBuOSFetchedCfg *cfg);
int  wubu_os_fetched_validate_config(const WuBuOSFetchedCfg *cfg);
int  wubu_os_fetched_init(WuBuOSFetchedStore *store, const WuBuOSFetchedCfg *cfg);
void wubu_os_fetched_destroy(WuBuOSFetchedStore *store);

int  wubu_os_fetched_store(WuBuOSFetchedStore *store,
                           const WuBuOSFetchedRequest *req,
                           WuBuOSFetchedTicket *out_ticket);

int  wubu_os_fetched_consume(WuBuOSFetchedStore *store, const char *owner,
                             uint64_t handle, uint64_t now_tick,
                             unsigned char *out_buf, size_t out_cap,
                             size_t *out_len);

int  wubu_os_fetched_expire(WuBuOSFetchedStore *store, uint64_t now_tick,
                            uint64_t *out_swept);
int  wubu_os_fetched_cleanup(WuBuOSFetchedStore *store,
                             WuBuOSFetchedCleanupReport *out);
bool wubu_os_fetched_is_expired(const WuBuOSFetchedStore *store,
                                uint64_t handle, uint64_t now_tick);
/* Transform tags reported by wubu_os_fetched_normalize(). */
#define WUBU_OS_FETCHED_NORM_STRIPPED     (1u << 0)
#define WUBU_OS_FETCHED_NORM_CASE_FOLDED  (1u << 1)
#define WUBU_OS_FETCHED_NORM_DECODED      (1u << 2)
#define WUBU_OS_FETCHED_NORM_HOMOGLYPH    (1u << 3)
#define WUBU_OS_FETCHED_NORM_LEETSPEAK    (1u << 4)

/* Deterministic canonical view used before instruction-like matching.
 *
 * Strips ASCII whitespace/control, zero-width, bidi, tag and combining marks;
 * folds fullwidth ASCII, common Cyrillic/Greek homoglyphs and leetspeak
 * digits; decodes HTML entities, percent escapes and backslash escapes.
 * Output never exceeds len bytes.  Returns the normalized length; writes at
 * most out_cap bytes, so out == NULL queries the required length.  Optional
 * out_transforms receives a bitmask of the WUBU_OS_FETCHED_NORM_* tags. */
size_t wubu_os_fetched_normalize(const void *content, size_t len,
                                 unsigned char *out, size_t out_cap,
                                 uint32_t *out_transforms);
bool wubu_os_fetched_is_instruction_like(const WuBuOSFetchedCfg *cfg,
                                         const void *content, size_t len);
void wubu_os_fetched_stats(const WuBuOSFetchedStore *store,
                           WuBuOSFetchedStats *out);
const char *wubu_os_fetched_status_name(int rc);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_FETCHED_H */

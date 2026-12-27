/*
 * wubu_os_restricted_view.h -- Rooted restricted file view for WuBuOS agents.
 *
 * An agent task is handed a directory root and every path it supplies is
 * resolved through an anchored directory descriptor:
 *
 *   - ".." components are rejected outright (escape attempt),
 *   - absolute paths outside the root are rejected (component-boundary check),
 *   - symbolic links are never followed (every component is lstat-checked and
 *     opened with O_NOFOLLOW), so a symlink escape fails closed.
 *
 * Nothing here re-implements the fetched-content lifecycle, the taint log,
 * versioned memory, note provenance, the shell session manager or the
 * filesystem journal.  All structural limits live in WuBuOSRestrictedViewCfg
 * and every allowed/denied resolution is recorded as a deterministic trace
 * that later wizard-training stages can consume.
 */
#ifndef WUBU_OS_RESTRICTED_VIEW_H
#define WUBU_OS_RESTRICTED_VIEW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_RESTRICTED_VIEW_PATH_MAX     1024u
#define WUBU_OS_RESTRICTED_VIEW_REASON_MAX   32u
#define WUBU_OS_RESTRICTED_VIEW_SHA256_BYTES 32u

/* Status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_RESTRICTED_VIEW_OK           0
#define WUBU_OS_RESTRICTED_VIEW_EINVAL      (-1)
#define WUBU_OS_RESTRICTED_VIEW_ETRAVERSAL  (-2)
#define WUBU_OS_RESTRICTED_VIEW_EOUTSIDE    (-3)
#define WUBU_OS_RESTRICTED_VIEW_ESYMLINK    (-4)
#define WUBU_OS_RESTRICTED_VIEW_ENOTFOUND   (-5)
#define WUBU_OS_RESTRICTED_VIEW_ENOTDIR     (-6)
#define WUBU_OS_RESTRICTED_VIEW_EIO         (-7)
#define WUBU_OS_RESTRICTED_VIEW_EBUDGET     (-8)
#define WUBU_OS_RESTRICTED_VIEW_ECONFIG     (-9)
#define WUBU_OS_RESTRICTED_VIEW_EACCES      (-10)

typedef struct {
    char     root[WUBU_OS_RESTRICTED_VIEW_PATH_MAX]; /* allowed root dir      */
    uint32_t max_path_bytes;                          /* normalized path cap   */
    uint32_t max_components;                          /* path component cap    */
    uint32_t max_read_bytes;                          /* read_file byte cap    */
    uint32_t trace_capacity;                          /* training trace slots  */
    bool     allow_absolute_inside_root;              /* accept root-prefixed  */
} WuBuOSRestrictedViewCfg;

typedef struct {
    uint64_t resolved;
    uint64_t opened;
    uint64_t reads;
    uint64_t allowed;
    uint64_t denied;
    uint64_t denied_traversal;
    uint64_t denied_outside;
    uint64_t denied_symlink;
    uint64_t denied_other;
    uint64_t trace_records;
    uint64_t trace_dropped;
} WuBuOSRestrictedViewStats;

typedef struct {
    bool     allowed;
    int      status;
    bool     absolute_input;
    char     requested[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char     relative[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char     resolved[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char     reason[WUBU_OS_RESTRICTED_VIEW_REASON_MAX];
} WuBuOSRestrictedViewResolution;

typedef struct {
    uint64_t seq;
    bool     allowed;
    int      status;
    bool     absolute_input;
    char     requested[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char     relative[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char     resolved[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char     reason[WUBU_OS_RESTRICTED_VIEW_REASON_MAX];
} WuBuOSRestrictedViewTrace;

typedef struct {
    WuBuOSRestrictedViewCfg    cfg;
    int                        root_fd;
    char                       root_real[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    size_t                     root_len;
    WuBuOSRestrictedViewStats  stats;
    WuBuOSRestrictedViewTrace *traces;
    size_t                     trace_count;
    size_t                     trace_cap;
    uint64_t                   trace_seq;
    bool                       ready;
} WuBuOSRestrictedView;

void wubu_os_restricted_view_default_config(WuBuOSRestrictedViewCfg *cfg);
int  wubu_os_restricted_view_validate_config(const WuBuOSRestrictedViewCfg *cfg);
int  wubu_os_restricted_view_init(WuBuOSRestrictedView *view,
                                  const WuBuOSRestrictedViewCfg *cfg);
void wubu_os_restricted_view_destroy(WuBuOSRestrictedView *view);

/* Pure resolution: validates and lstat-walks the path without opening a file
 * descriptor for the target.  Records one training trace. */
int  wubu_os_restricted_view_resolve(WuBuOSRestrictedView *view,
                                     const char *requested,
                                     WuBuOSRestrictedViewResolution *out);

/* Resolves then opens with O_NOFOLLOW | O_CLOEXEC.  Returns an fd >= 0 or a
 * negative WUBU_OS_RESTRICTED_VIEW_* status; records one training trace. */
int  wubu_os_restricted_view_open_file(WuBuOSRestrictedView *view,
                                       const char *requested, int flags,
                                       WuBuOSRestrictedViewResolution *out);

/* Bounded read of a regular file inside the view.  Records one trace. */
int  wubu_os_restricted_view_read_file(WuBuOSRestrictedView *view,
                                       const char *requested,
                                       char *out, size_t cap, size_t *out_len,
                                       WuBuOSRestrictedViewResolution *out_res);

size_t wubu_os_restricted_view_trace_count(const WuBuOSRestrictedView *view);
int  wubu_os_restricted_view_trace_get(const WuBuOSRestrictedView *view,
                                       size_t index,
                                       WuBuOSRestrictedViewTrace *out);
uint64_t wubu_os_restricted_view_trace_seq(const WuBuOSRestrictedView *view);
int  wubu_os_restricted_view_trace_digest(const WuBuOSRestrictedView *view,
                                          uint8_t out[WUBU_OS_RESTRICTED_VIEW_SHA256_BYTES]);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_RESTRICTED_VIEW_H */

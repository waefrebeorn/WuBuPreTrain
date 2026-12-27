/*
 * wubu_os_restricted_view.c -- Rooted restricted file view for WuBuOS agents.
 *
 * Every path is normalized against a canonical root, then walked one
 * component at a time from an anchored directory descriptor.  ".." is a hard
 * error, absolute inputs must be component-boundary descendants of the root,
 * and every component is lstat-checked plus opened with O_NOFOLLOW so a
 * symbolic link (in-root or escaping) fails closed with ESYMLINK.
 *
 * All structural limits come from WuBuOSRestrictedViewCfg.  The module is
 * standalone: it does not re-implement any other wubuos subsystem.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_restricted_view.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* SHA-256 over the deterministic resolution trace                           */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} RvSha256;

static uint32_t rv_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static const uint32_t rv_sha_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void rv_sha256_block(RvSha256 *s, const uint8_t block[64])
{
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rv_rotr32(w[i - 15], 7u) ^
                      rv_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = rv_rotr32(w[i - 2], 17u) ^
                      rv_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = rv_rotr32(e, 6u) ^ rv_rotr32(e, 11u) ^
                      rv_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + rv_sha_k[i] + w[i];
        uint32_t s0 = rv_rotr32(a, 2u) ^ rv_rotr32(a, 13u) ^
                      rv_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void rv_sha256_init(RvSha256 *s)
{
    memset(s, 0, sizeof(*s));
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
}

static void rv_sha256_update(RvSha256 *s, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    if (!p || len == 0u) return;
    s->bits += (uint64_t)len * 8u;
    while (len > 0u) {
        size_t take = 64u - s->used;
        if (take > len) take = len;
        memcpy(s->block + s->used, p, take);
        s->used += take;
        p += take;
        len -= take;
        if (s->used == 64u) {
            rv_sha256_block(s, s->block);
            s->used = 0u;
        }
    }
}

static void rv_sha256_final(RvSha256 *s, uint8_t out[WUBU_OS_RESTRICTED_VIEW_SHA256_BYTES])
{
    uint64_t bits = s->bits;
    uint8_t pad[128];
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    size_t pad_len = (s->used < 56u) ? (56u - s->used) : (120u - s->used);
    uint8_t len_be[8];
    for (int i = 0; i < 8; i++) {
        len_be[7 - i] = (uint8_t)((bits >> (8u * (unsigned)i)) & 0xFFu);
    }
    rv_sha256_update(s, pad, pad_len);
    s->bits = bits;
    rv_sha256_update(s, len_be, sizeof(len_be));
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)((s->h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((s->h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((s->h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(s->h[i] & 0xFFu);
    }
}

static void rv_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void rv_put_u64(uint8_t *p, uint64_t v)
{
    rv_put_u32(p, (uint32_t)(v & 0xFFFFFFFFull));
    rv_put_u32(p + 4, (uint32_t)(v >> 32));
}

/* ------------------------------------------------------------------------- */
/* Small string / status helpers                                             */
/* ------------------------------------------------------------------------- */

static void rv_copy_string(char *dst, size_t cap, const char *src)
{
    if (cap == 0u) return;
    size_t i = 0;
    if (src) {
        for (; i + 1u < cap && src[i] != '\0'; i++) dst[i] = src[i];
    }
    dst[i] = '\0';
}

static const char *rv_status_reason(int status)
{
    switch (status) {
    case WUBU_OS_RESTRICTED_VIEW_OK:         return "allowed";
    case WUBU_OS_RESTRICTED_VIEW_EINVAL:     return "invalid";
    case WUBU_OS_RESTRICTED_VIEW_ETRAVERSAL: return "dotdot";
    case WUBU_OS_RESTRICTED_VIEW_EOUTSIDE:   return "outside_root";
    case WUBU_OS_RESTRICTED_VIEW_ESYMLINK:   return "symlink";
    case WUBU_OS_RESTRICTED_VIEW_ENOTFOUND:  return "not_found";
    case WUBU_OS_RESTRICTED_VIEW_ENOTDIR:    return "not_dir";
    case WUBU_OS_RESTRICTED_VIEW_EIO:        return "io";
    case WUBU_OS_RESTRICTED_VIEW_EBUDGET:    return "budget";
    case WUBU_OS_RESTRICTED_VIEW_ECONFIG:    return "config";
    case WUBU_OS_RESTRICTED_VIEW_EACCES:     return "access";
    default:                                 return "denied";
    }
}

static int rv_errno_status(int err)
{
    switch (err) {
    case ENOENT:      return WUBU_OS_RESTRICTED_VIEW_ENOTFOUND;
    case ENOTDIR:     return WUBU_OS_RESTRICTED_VIEW_ENOTDIR;
    case ELOOP:       return WUBU_OS_RESTRICTED_VIEW_ESYMLINK;
    case EACCES:
    case EPERM:       return WUBU_OS_RESTRICTED_VIEW_EACCES;
    case ENAMETOOLONG:return WUBU_OS_RESTRICTED_VIEW_EBUDGET;
    default:          return WUBU_OS_RESTRICTED_VIEW_EIO;
    }
}

static void rv_mark_denied(WuBuOSRestrictedViewResolution *res, int status)
{
    res->allowed = false;
    res->status = status;
    rv_copy_string(res->reason, sizeof(res->reason), rv_status_reason(status));
}

/* ------------------------------------------------------------------------- */
/* Path normalization                                                        */
/* ------------------------------------------------------------------------- */

typedef struct {
    bool   absolute;
    char   relative[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    size_t relative_len;
} RvParsedPath;

static int rv_parse_path(const WuBuOSRestrictedView *view, const char *requested,
                         RvParsedPath *parsed)
{
    memset(parsed, 0, sizeof(*parsed));
    size_t in_len = strlen(requested);
    if (in_len == 0u) return WUBU_OS_RESTRICTED_VIEW_EINVAL;
    if (in_len > (size_t)view->cfg.max_path_bytes) {
        return WUBU_OS_RESTRICTED_VIEW_EBUDGET;
    }

    const char *cursor = requested;
    parsed->absolute = (requested[0] == '/');
    if (parsed->absolute) {
        if (!view->cfg.allow_absolute_inside_root) {
            return WUBU_OS_RESTRICTED_VIEW_EOUTSIDE;
        }
        if (in_len < view->root_len) return WUBU_OS_RESTRICTED_VIEW_EOUTSIDE;
        if (memcmp(requested, view->root_real, view->root_len) != 0) {
            return WUBU_OS_RESTRICTED_VIEW_EOUTSIDE;
        }
        char boundary = requested[view->root_len];
        if (boundary != '\0' && boundary != '/') {
            return WUBU_OS_RESTRICTED_VIEW_EOUTSIDE;
        }
        cursor = requested + view->root_len;
    }

    uint32_t components = 0u;
    while (*cursor != '\0') {
        while (*cursor == '/') cursor++;
        if (*cursor == '\0') break;
        const char *start = cursor;
        while (*cursor != '\0' && *cursor != '/') cursor++;
        size_t comp_len = (size_t)(cursor - start);
        if (comp_len == 2u && start[0] == '.' && start[1] == '.') {
            return WUBU_OS_RESTRICTED_VIEW_ETRAVERSAL;
        }
        if (comp_len == 1u && start[0] == '.') continue;
        components++;
        if (components > view->cfg.max_components) {
            return WUBU_OS_RESTRICTED_VIEW_EBUDGET;
        }
        size_t needed = parsed->relative_len +
                        (parsed->relative_len > 0u ? 1u : 0u) + comp_len;
        if (needed >= sizeof(parsed->relative) ||
            needed > (size_t)view->cfg.max_path_bytes) {
            return WUBU_OS_RESTRICTED_VIEW_EBUDGET;
        }
        if (parsed->relative_len > 0u) {
            parsed->relative[parsed->relative_len++] = '/';
        }
        memcpy(parsed->relative + parsed->relative_len, start, comp_len);
        parsed->relative_len += comp_len;
        parsed->relative[parsed->relative_len] = '\0';
    }
    return WUBU_OS_RESTRICTED_VIEW_OK;
}

/* ------------------------------------------------------------------------- */
/* Component-wise anchored walk                                              */
/* ------------------------------------------------------------------------- */

static int rv_walk_path(const WuBuOSRestrictedView *view, const char *relative,
                        int *out_fd, int open_flags, bool allow_create)
{
    if (relative[0] == '\0') {
        struct stat st;
        if (fstat(view->root_fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
            return WUBU_OS_RESTRICTED_VIEW_ENOTDIR;
        }
        if (out_fd) {
            int fd = openat(view->root_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (fd < 0) return rv_errno_status(errno);
            *out_fd = fd;
        }
        return WUBU_OS_RESTRICTED_VIEW_OK;
    }

    char work[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    size_t len = strlen(relative);
    if (len >= sizeof(work)) return WUBU_OS_RESTRICTED_VIEW_EBUDGET;
    memcpy(work, relative, len + 1u);

    int cur = view->root_fd;
    bool owned = false;
    int rc = WUBU_OS_RESTRICTED_VIEW_OK;
    char *p = work;

    for (;;) {
        char *slash = strchr(p, '/');
        if (slash) *slash = '\0';
        bool last = (slash == NULL);

        struct stat st;
        int sret = fstatat(cur, p, &st, AT_SYMLINK_NOFOLLOW);
        if (sret != 0) {
            int err = errno;
            if (!(last && allow_create && err == ENOENT)) {
                rc = rv_errno_status(err);
                break;
            }
        } else if (S_ISLNK(st.st_mode)) {
            rc = WUBU_OS_RESTRICTED_VIEW_ESYMLINK;
            break;
        } else if (!last && !S_ISDIR(st.st_mode)) {
            rc = WUBU_OS_RESTRICTED_VIEW_ENOTDIR;
            break;
        }

        if (!last) {
            int next = openat(cur, p, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (next < 0) {
                rc = rv_errno_status(errno);
                break;
            }
            if (owned) (void)close(cur);
            cur = next;
            owned = true;
            p = slash + 1;
            continue;
        }

        if (out_fd) {
            int fd = openat(cur, p, open_flags | O_NOFOLLOW | O_CLOEXEC);
            if (fd < 0) {
                rc = rv_errno_status(errno);
                break;
            }
            struct stat fst;
            if (fstat(fd, &fst) != 0) {
                (void)close(fd);
                rc = WUBU_OS_RESTRICTED_VIEW_EIO;
                break;
            }
            if (S_ISLNK(fst.st_mode)) {
                (void)close(fd);
                rc = WUBU_OS_RESTRICTED_VIEW_ESYMLINK;
                break;
            }
            *out_fd = fd;
        }
        break;
    }

    if (owned) (void)close(cur);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Resolution core + trace recording                                         */
/* ------------------------------------------------------------------------- */

static int rv_resolve_impl(const WuBuOSRestrictedView *view, const char *requested,
                           WuBuOSRestrictedViewResolution *res)
{
    memset(res, 0, sizeof(*res));
    res->allowed = false;
    res->status = WUBU_OS_RESTRICTED_VIEW_OK;

    if (!view || !view->ready || requested == NULL) {
        rv_mark_denied(res, WUBU_OS_RESTRICTED_VIEW_EINVAL);
        return res->status;
    }
    size_t req_len = strlen(requested);
    if (req_len > (size_t)view->cfg.max_path_bytes ||
        req_len >= sizeof(res->requested)) {
        rv_mark_denied(res, WUBU_OS_RESTRICTED_VIEW_EBUDGET);
        return res->status;
    }
    memcpy(res->requested, requested, req_len + 1u);

    RvParsedPath parsed;
    int st = rv_parse_path(view, requested, &parsed);
    if (st != WUBU_OS_RESTRICTED_VIEW_OK) {
        rv_mark_denied(res, st);
        return st;
    }
    res->absolute_input = parsed.absolute;
    memcpy(res->relative, parsed.relative, parsed.relative_len + 1u);

    st = rv_walk_path(view, parsed.relative, NULL, 0, false);
    if (st != WUBU_OS_RESTRICTED_VIEW_OK) {
        rv_mark_denied(res, st);
        return st;
    }

    size_t total = view->root_len;
    if (parsed.relative_len > 0u) {
        total = view->root_len + 1u + parsed.relative_len;
    }
    if (total >= sizeof(res->resolved)) {
        rv_mark_denied(res, WUBU_OS_RESTRICTED_VIEW_EBUDGET);
        return res->status;
    }
    memcpy(res->resolved, view->root_real, view->root_len);
    if (parsed.relative_len > 0u) {
        res->resolved[view->root_len] = '/';
        memcpy(res->resolved + view->root_len + 1u, parsed.relative,
               parsed.relative_len + 1u);
    } else {
        res->resolved[view->root_len] = '\0';
    }

    res->allowed = true;
    res->status = WUBU_OS_RESTRICTED_VIEW_OK;
    rv_copy_string(res->reason, sizeof(res->reason),
                   rv_status_reason(WUBU_OS_RESTRICTED_VIEW_OK));
    return WUBU_OS_RESTRICTED_VIEW_OK;
}

static void rv_record(WuBuOSRestrictedView *view,
                      const WuBuOSRestrictedViewResolution *res)
{
    if (!view) return;
    if (res->allowed) {
        view->stats.allowed++;
    } else {
        view->stats.denied++;
        switch (res->status) {
        case WUBU_OS_RESTRICTED_VIEW_ETRAVERSAL:
            view->stats.denied_traversal++;
            break;
        case WUBU_OS_RESTRICTED_VIEW_EOUTSIDE:
            view->stats.denied_outside++;
            break;
        case WUBU_OS_RESTRICTED_VIEW_ESYMLINK:
            view->stats.denied_symlink++;
            break;
        default:
            view->stats.denied_other++;
            break;
        }
    }
    if (view->trace_cap == 0u || view->traces == NULL) return;
    if (view->trace_count >= view->trace_cap) {
        view->stats.trace_dropped++;
        return;
    }
    WuBuOSRestrictedViewTrace *t = &view->traces[view->trace_count];
    memset(t, 0, sizeof(*t));
    t->seq = ++view->trace_seq;
    t->allowed = res->allowed;
    t->status = res->status;
    t->absolute_input = res->absolute_input;
    rv_copy_string(t->requested, sizeof(t->requested), res->requested);
    rv_copy_string(t->relative, sizeof(t->relative), res->relative);
    rv_copy_string(t->resolved, sizeof(t->resolved), res->resolved);
    rv_copy_string(t->reason, sizeof(t->reason), res->reason);
    view->trace_count++;
    view->stats.trace_records++;
}

/* ------------------------------------------------------------------------- */
/* Public configuration / lifecycle                                          */
/* ------------------------------------------------------------------------- */

void wubu_os_restricted_view_default_config(WuBuOSRestrictedViewCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_path_bytes = WUBU_OS_RESTRICTED_VIEW_PATH_MAX - 1u;
    cfg->max_components = 64u;
    cfg->max_read_bytes = 1u << 20;
    cfg->trace_capacity = 256u;
    cfg->allow_absolute_inside_root = true;
}

int wubu_os_restricted_view_validate_config(const WuBuOSRestrictedViewCfg *cfg)
{
    if (!cfg) return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    const void *nul = memchr(cfg->root, '\0', sizeof(cfg->root));
    if (!nul) return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    size_t root_len = (size_t)((const char *)nul - cfg->root);
    if (root_len == 0u) return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    if (cfg->max_path_bytes == 0u ||
        cfg->max_path_bytes >= WUBU_OS_RESTRICTED_VIEW_PATH_MAX) {
        return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    }
    if (cfg->max_components == 0u) return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    if (cfg->max_read_bytes == 0u) return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    if (cfg->trace_capacity > (1u << 20)) return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    return WUBU_OS_RESTRICTED_VIEW_OK;
}

int wubu_os_restricted_view_init(WuBuOSRestrictedView *view,
                                 const WuBuOSRestrictedViewCfg *cfg)
{
    if (!view || !cfg) return WUBU_OS_RESTRICTED_VIEW_EINVAL;
    memset(view, 0, sizeof(*view));
    view->root_fd = -1;

    int rc = wubu_os_restricted_view_validate_config(cfg);
    if (rc != WUBU_OS_RESTRICTED_VIEW_OK) return rc;

    char *canonical = realpath(cfg->root, NULL);
    if (!canonical) return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    size_t root_len = strlen(canonical);
    if (root_len == 0u || root_len >= sizeof(view->root_real) ||
        root_len > (size_t)cfg->max_path_bytes) {
        free(canonical);
        return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    }

    int fd = open(canonical, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        free(canonical);
        return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
        (void)close(fd);
        free(canonical);
        return WUBU_OS_RESTRICTED_VIEW_ECONFIG;
    }

    view->cfg = *cfg;
    memcpy(view->root_real, canonical, root_len + 1u);
    view->root_len = root_len;
    view->root_fd = fd;
    free(canonical);

    if (view->cfg.trace_capacity > 0u) {
        view->traces = calloc((size_t)view->cfg.trace_capacity,
                              sizeof(*view->traces));
        if (!view->traces) {
            (void)close(view->root_fd);
            view->root_fd = -1;
            return WUBU_OS_RESTRICTED_VIEW_EIO;
        }
        view->trace_cap = (size_t)view->cfg.trace_capacity;
    }
    view->trace_count = 0u;
    view->trace_seq = 0u;
    view->ready = true;
    return WUBU_OS_RESTRICTED_VIEW_OK;
}

void wubu_os_restricted_view_destroy(WuBuOSRestrictedView *view)
{
    if (!view) return;
    if (view->ready && view->root_fd >= 0) {
        (void)close(view->root_fd);
    }
    free(view->traces);
    memset(view, 0, sizeof(*view));
    view->root_fd = -1;
}

/* ------------------------------------------------------------------------- */
/* Public resolution / file access                                           */
/* ------------------------------------------------------------------------- */

int wubu_os_restricted_view_resolve(WuBuOSRestrictedView *view,
                                    const char *requested,
                                    WuBuOSRestrictedViewResolution *out)
{
    if (!view) return WUBU_OS_RESTRICTED_VIEW_EINVAL;
    view->stats.resolved++;
    WuBuOSRestrictedViewResolution local;
    WuBuOSRestrictedViewResolution *dst = out ? out : &local;
    int rc = rv_resolve_impl(view, requested, dst);
    rv_record(view, dst);
    return rc;
}

int wubu_os_restricted_view_open_file(WuBuOSRestrictedView *view,
                                      const char *requested, int flags,
                                      WuBuOSRestrictedViewResolution *out)
{
    if (!view) return WUBU_OS_RESTRICTED_VIEW_EINVAL;
    view->stats.opened++;
    WuBuOSRestrictedViewResolution local;
    WuBuOSRestrictedViewResolution *dst = out ? out : &local;
    int rc = rv_resolve_impl(view, requested, dst);
    if (rc != WUBU_OS_RESTRICTED_VIEW_OK) {
        rv_record(view, dst);
        return rc;
    }
    int fd = -1;
    bool allow_create = (flags & O_CREAT) != 0;
    rc = rv_walk_path(view, dst->relative, &fd, flags, allow_create);
    if (rc != WUBU_OS_RESTRICTED_VIEW_OK) {
        rv_mark_denied(dst, rc);
        rv_record(view, dst);
        return rc;
    }
    rv_record(view, dst);
    return fd;
}

int wubu_os_restricted_view_read_file(WuBuOSRestrictedView *view,
                                      const char *requested,
                                      char *out, size_t cap, size_t *out_len,
                                      WuBuOSRestrictedViewResolution *out_res)
{
    if (!view) return WUBU_OS_RESTRICTED_VIEW_EINVAL;
    view->stats.reads++;
    if (out_len) *out_len = 0u;

    WuBuOSRestrictedViewResolution local;
    WuBuOSRestrictedViewResolution *dst = out_res ? out_res : &local;
    int rc = rv_resolve_impl(view, requested, dst);
    if (rc != WUBU_OS_RESTRICTED_VIEW_OK) {
        rv_record(view, dst);
        return rc;
    }
    if (out == NULL || cap == 0u || out_len == NULL) {
        rv_mark_denied(dst, WUBU_OS_RESTRICTED_VIEW_EINVAL);
        rv_record(view, dst);
        return WUBU_OS_RESTRICTED_VIEW_EINVAL;
    }

    int fd = -1;
    rc = rv_walk_path(view, dst->relative, &fd, O_RDONLY, false);
    if (rc != WUBU_OS_RESTRICTED_VIEW_OK) {
        rv_mark_denied(dst, rc);
        rv_record(view, dst);
        return rc;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        (void)close(fd);
        rv_mark_denied(dst, WUBU_OS_RESTRICTED_VIEW_EIO);
        rv_record(view, dst);
        return dst->status;
    }
    if (!S_ISREG(st.st_mode)) {
        (void)close(fd);
        rv_mark_denied(dst, WUBU_OS_RESTRICTED_VIEW_EINVAL);
        rv_record(view, dst);
        return dst->status;
    }
    if (st.st_size < 0 ||
        (uint64_t)st.st_size > (uint64_t)view->cfg.max_read_bytes ||
        (uint64_t)st.st_size > (uint64_t)cap) {
        (void)close(fd);
        rv_mark_denied(dst, WUBU_OS_RESTRICTED_VIEW_EBUDGET);
        rv_record(view, dst);
        return dst->status;
    }

    size_t want = (size_t)st.st_size;
    size_t got = 0u;
    rc = WUBU_OS_RESTRICTED_VIEW_OK;
    while (got < want) {
        ssize_t n = read(fd, out + got, want - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            rc = WUBU_OS_RESTRICTED_VIEW_EIO;
            break;
        }
        if (n == 0) {
            rc = WUBU_OS_RESTRICTED_VIEW_EIO;
            break;
        }
        got += (size_t)n;
    }
    (void)close(fd);

    if (rc != WUBU_OS_RESTRICTED_VIEW_OK) {
        rv_mark_denied(dst, rc);
        rv_record(view, dst);
        return rc;
    }
    *out_len = got;
    rv_record(view, dst);
    return WUBU_OS_RESTRICTED_VIEW_OK;
}

/* ------------------------------------------------------------------------- */
/* Training traces                                                           */
/* ------------------------------------------------------------------------- */

size_t wubu_os_restricted_view_trace_count(const WuBuOSRestrictedView *view)
{
    if (!view) return 0u;
    return view->trace_count;
}

uint64_t wubu_os_restricted_view_trace_seq(const WuBuOSRestrictedView *view)
{
    if (!view) return 0u;
    return view->trace_seq;
}

int wubu_os_restricted_view_trace_get(const WuBuOSRestrictedView *view,
                                      size_t index,
                                      WuBuOSRestrictedViewTrace *out)
{
    if (!view || !out) return WUBU_OS_RESTRICTED_VIEW_EINVAL;
    if (index >= view->trace_count) {
        return WUBU_OS_RESTRICTED_VIEW_ENOTFOUND;
    }
    *out = view->traces[index];
    return WUBU_OS_RESTRICTED_VIEW_OK;
}

static void rv_hash_string(RvSha256 *ctx, const char *text)
{
    size_t len = text ? strlen(text) : 0u;
    uint8_t hdr[4];
    rv_put_u32(hdr, (uint32_t)len);
    rv_sha256_update(ctx, hdr, sizeof(hdr));
    if (len > 0u) rv_sha256_update(ctx, text, len);
}

int wubu_os_restricted_view_trace_digest(const WuBuOSRestrictedView *view,
                                         uint8_t out[WUBU_OS_RESTRICTED_VIEW_SHA256_BYTES])
{
    if (!view || !out || !view->ready) {
        return WUBU_OS_RESTRICTED_VIEW_EINVAL;
    }
    RvSha256 ctx;
    rv_sha256_init(&ctx);
    uint8_t buf[8];
    for (size_t i = 0u; i < view->trace_count; i++) {
        const WuBuOSRestrictedViewTrace *t = &view->traces[i];
        rv_put_u64(buf, t->seq);
        rv_sha256_update(&ctx, buf, sizeof(buf));
        rv_put_u32(buf, (uint32_t)t->status);
        rv_sha256_update(&ctx, buf, 4u);
        uint8_t flags = (uint8_t)((t->allowed ? 1u : 0u) |
                                  (t->absolute_input ? 2u : 0u));
        rv_sha256_update(&ctx, &flags, 1u);
        rv_hash_string(&ctx, t->requested);
        rv_hash_string(&ctx, t->relative);
        rv_hash_string(&ctx, t->resolved);
        rv_hash_string(&ctx, t->reason);
    }
    rv_sha256_final(&ctx, out);
    return WUBU_OS_RESTRICTED_VIEW_OK;
}

/*
 * wubu_os_exec_allow.c -- Executable launch confinement for WuBuOS agents.
 *
 * The allowed view is anchored on a directory descriptor opened once at init.
 * Every requested executable is normalized and walked component by component
 * from that anchor with AT_SYMLINK_NOFOLLOW / O_NOFOLLOW, then checked against
 * an explicit allow list.  Denials are fail-closed: ".." traversal, absolute
 * paths outside the view, prefix-confusable siblings, symlinks (including
 * escaping links), non-regular targets, non-executable files and binaries not
 * on the allow list are all rejected.
 *
 * authorize_fd() returns the exact O_NOFOLLOW | O_CLOEXEC descriptor that was
 * authorized so a caller can fexecve() it without re-resolving a path; spawn()
 * does that in a forked child and refuses to fork at all when the request is
 * denied.  Every decision is recorded in a deterministic hash-chained trace.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_exec_allow.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Deterministic hash chain (64-bit FNV-1a, same chain as sibling wubuos)    */
/* ------------------------------------------------------------------------- */

static uint64_t ea_fnv_offset(void)
{
    return 1469598103934665603ull;
}

static uint64_t ea_fnv_mix_u64(uint64_t hash, uint64_t value)
{
    for (unsigned shift = 0; shift < 64u; shift += 8u) {
        hash ^= (value >> shift) & 0xffu;
        hash *= 1099511628211ull;
    }
    return hash;
}

static uint64_t ea_fnv_mix_bytes(uint64_t hash, const void *data, size_t len)
{
    const unsigned char *bytes = (const unsigned char *)data;
    for (size_t index = 0u; index < len; index++) {
        hash ^= (uint64_t)bytes[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

/* ------------------------------------------------------------------------- */
/* Small string / status helpers                                             */
/* ------------------------------------------------------------------------- */

static void ea_copy_string(char *dst, size_t cap, const char *src)
{
    if (cap == 0u) return;
    size_t i = 0u;
    if (src) {
        for (; i + 1u < cap && src[i] != '\0'; i++) dst[i] = src[i];
    }
    dst[i] = '\0';
}

static const char *ea_status_reason(int status)
{
    switch (status) {
    case WUBU_OS_EXEC_ALLOW_OK:          return "allowed";
    case WUBU_OS_EXEC_ALLOW_EINVAL:      return "invalid";
    case WUBU_OS_EXEC_ALLOW_ETRAVERSAL:  return "dotdot";
    case WUBU_OS_EXEC_ALLOW_EOUTSIDE:    return "outside_view";
    case WUBU_OS_EXEC_ALLOW_ESYMLINK:    return "symlink";
    case WUBU_OS_EXEC_ALLOW_ENOTFOUND:   return "not_found";
    case WUBU_OS_EXEC_ALLOW_ENOTDIR:     return "not_dir";
    case WUBU_OS_EXEC_ALLOW_ENOTREG:     return "not_regular";
    case WUBU_OS_EXEC_ALLOW_ENOTEXEC:    return "not_executable";
    case WUBU_OS_EXEC_ALLOW_ENOTALLOWED: return "not_allowlisted";
    case WUBU_OS_EXEC_ALLOW_EIO:         return "io";
    case WUBU_OS_EXEC_ALLOW_EBUDGET:     return "budget";
    case WUBU_OS_EXEC_ALLOW_ECONFIG:     return "config";
    case WUBU_OS_EXEC_ALLOW_EACCES:      return "access";
    case WUBU_OS_EXEC_ALLOW_EFULL:       return "full";
    case WUBU_OS_EXEC_ALLOW_EEXEC:       return "exec";
    case WUBU_OS_EXEC_ALLOW_ENOMEM:      return "nomem";
    case WUBU_OS_EXEC_ALLOW_EINTERP:     return "interpreter";
    default:                             return "denied";
    }
}

static int ea_errno_status(int err)
{
    switch (err) {
    case ENOENT:
        return WUBU_OS_EXEC_ALLOW_ENOTFOUND;
    case ENOTDIR:
        return WUBU_OS_EXEC_ALLOW_ENOTDIR;
    case ELOOP:
        return WUBU_OS_EXEC_ALLOW_ESYMLINK;
    case EACCES:
    case EPERM:
        return WUBU_OS_EXEC_ALLOW_EACCES;
    case ENAMETOOLONG:
        return WUBU_OS_EXEC_ALLOW_EBUDGET;
    default:
        return WUBU_OS_EXEC_ALLOW_EIO;
    }
}

static void ea_mark_denied(WuBuOSExecAllowDecision *res, int status)
{
    res->allowed = false;
    res->status = status;
    ea_copy_string(res->reason, sizeof(res->reason), ea_status_reason(status));
}

/* ------------------------------------------------------------------------- */
/* Path normalization                                                        */
/* ------------------------------------------------------------------------- */

typedef struct {
    bool   absolute;
    char   relative[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    size_t relative_len;
} EaParsedPath;

static int ea_parse_path(const WuBuOSExecAllow *exec, const char *requested,
                         EaParsedPath *parsed)
{
    memset(parsed, 0, sizeof(*parsed));
    size_t in_len = strlen(requested);
    if (in_len == 0u) {
        return WUBU_OS_EXEC_ALLOW_EINVAL;
    }
    if (in_len > (size_t)exec->cfg.max_path_bytes) {
        return WUBU_OS_EXEC_ALLOW_EBUDGET;
    }

    const char *cursor = requested;
    parsed->absolute = (requested[0] == '/');
    if (parsed->absolute) {
        if (!exec->cfg.allow_absolute_inside_root) {
            return WUBU_OS_EXEC_ALLOW_EOUTSIDE;
        }
        if (in_len < exec->root_len) {
            return WUBU_OS_EXEC_ALLOW_EOUTSIDE;
        }
        if (memcmp(requested, exec->root_real, exec->root_len) != 0) {
            return WUBU_OS_EXEC_ALLOW_EOUTSIDE;
        }
        char boundary = requested[exec->root_len];
        if (boundary != '\0' && boundary != '/') {
            return WUBU_OS_EXEC_ALLOW_EOUTSIDE;
        }
        cursor = requested + exec->root_len;
    }

    uint32_t components = 0u;
    while (*cursor != '\0') {
        while (*cursor == '/') cursor++;
        if (*cursor == '\0') break;
        const char *start = cursor;
        while (*cursor != '\0' && *cursor != '/') cursor++;
        size_t comp_len = (size_t)(cursor - start);
        if (comp_len == 2u && start[0] == '.' && start[1] == '.') {
            return WUBU_OS_EXEC_ALLOW_ETRAVERSAL;
        }
        if (comp_len == 1u && start[0] == '.') continue;
        components++;
        if (components > exec->cfg.max_components) {
            return WUBU_OS_EXEC_ALLOW_EBUDGET;
        }
        size_t needed = parsed->relative_len +
                        (parsed->relative_len > 0u ? 1u : 0u) + comp_len;
        if (needed >= sizeof(parsed->relative) ||
            needed > (size_t)exec->cfg.max_path_bytes) {
            return WUBU_OS_EXEC_ALLOW_EBUDGET;
        }
        if (parsed->relative_len > 0u) {
            parsed->relative[parsed->relative_len++] = '/';
        }
        memcpy(parsed->relative + parsed->relative_len, start, comp_len);
        parsed->relative_len += comp_len;
        parsed->relative[parsed->relative_len] = '\0';
    }

    if (parsed->relative_len == 0u) {
        return WUBU_OS_EXEC_ALLOW_EINVAL;
    }
    return WUBU_OS_EXEC_ALLOW_OK;
}

/* ------------------------------------------------------------------------- */
/* Allow-list lookup                                                         */
/* ------------------------------------------------------------------------- */

static int ea_find_allow(const WuBuOSExecAllow *exec, const char *relative,
                         uint32_t *out_index)
{
    for (uint32_t index = 0u; index < exec->allow_count; index++) {
        if (strcmp(exec->allow[index].path, relative) == 0) {
            if (out_index) *out_index = index;
            return 1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Component-wise anchored walk + executable checks                          */
/* ------------------------------------------------------------------------- */

static int ea_walk_path(const WuBuOSExecAllow *exec, const char *relative,
                        int *out_fd, struct stat *out_stat)
{
    char work[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    size_t len = strlen(relative);
    if (len == 0u || len >= sizeof(work)) {
        return WUBU_OS_EXEC_ALLOW_EBUDGET;
    }
    memcpy(work, relative, len + 1u);

    int cur = exec->root_fd;
    bool owned = false;
    int rc = WUBU_OS_EXEC_ALLOW_OK;
    char *p = work;

    for (;;) {
        char *slash = strchr(p, '/');
        if (slash) *slash = '\0';
        bool last = (slash == NULL);

        struct stat st;
        if (fstatat(cur, p, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            rc = ea_errno_status(errno);
            break;
        }
        if (S_ISLNK(st.st_mode)) {
            rc = WUBU_OS_EXEC_ALLOW_ESYMLINK;
            break;
        }
        if (!last) {
            if (!S_ISDIR(st.st_mode)) {
                rc = WUBU_OS_EXEC_ALLOW_ENOTDIR;
                break;
            }
            int next = openat(cur, p,
                              O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (next < 0) {
                rc = ea_errno_status(errno);
                break;
            }
            if (owned) (void)close(cur);
            cur = next;
            owned = true;
            p = slash + 1;
            continue;
        }

        if (!S_ISREG(st.st_mode)) {
            rc = WUBU_OS_EXEC_ALLOW_ENOTREG;
            break;
        }
        if ((st.st_mode & (S_IXUSR | S_IXGRP | S_IXOTH)) == 0) {
            rc = WUBU_OS_EXEC_ALLOW_ENOTEXEC;
            break;
        }

        int fd = openat(cur, p, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) {
            rc = ea_errno_status(errno);
            break;
        }
        struct stat fst;
        if (fstat(fd, &fst) != 0) {
            (void)close(fd);
            rc = WUBU_OS_EXEC_ALLOW_EIO;
            break;
        }
        if (!S_ISREG(fst.st_mode)) {
            (void)close(fd);
            rc = WUBU_OS_EXEC_ALLOW_ENOTREG;
            break;
        }
        if ((fst.st_mode & (S_IXUSR | S_IXGRP | S_IXOTH)) == 0) {
            (void)close(fd);
            rc = WUBU_OS_EXEC_ALLOW_ENOTEXEC;
            break;
        }
        if (fst.st_dev != st.st_dev || fst.st_ino != st.st_ino) {
            (void)close(fd);
            rc = WUBU_OS_EXEC_ALLOW_ESYMLINK;
            break;
        }
        if (out_stat) *out_stat = fst;
        if (out_fd) {
            *out_fd = fd;
        } else {
            (void)close(fd);
        }
        break;
    }

    if (owned) (void)close(cur);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Script interpreter confinement                                            */
/* ------------------------------------------------------------------------- */

/* Returns 1 and copies the shebang interpreter when fd is a "#!" script,
 * 0 when it is not a script, -1 when the shebang is malformed/oversized. */
static int ea_shebang_interpreter(int fd, char *out, size_t cap)
{
    char probe[WUBU_OS_EXEC_ALLOW_REASON_MAX * 8u];
    ssize_t n = pread(fd, probe, sizeof(probe) - 1u, 0);
    if (n < 2) return 0;
    probe[n] = '\0';
    if (probe[0] != '#' || probe[1] != '!') return 0;
    const char *p = probe + 2;
    while (*p == ' ' || *p == '\t') p++;
    const char *start = p;
    while (*p != '\0' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
    size_t len = (size_t)(p - start);
    if (len == 0u || len >= cap) return -1;
    memcpy(out, start, len);
    out[len] = '\0';
    return 1;
}

/* A script is confined only when its interpreter is itself an in-view,
 * non-script regular executable on the explicit allow list. */
static int ea_check_script_interpreter(const WuBuOSExecAllow *exec, int fd)
{
    char interp[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    int kind = ea_shebang_interpreter(fd, interp, sizeof(interp));
    if (kind == 0) return WUBU_OS_EXEC_ALLOW_OK;
    if (kind < 0) return WUBU_OS_EXEC_ALLOW_EINTERP;

    WuBuOSExecAllow absolute_view = *exec;
    absolute_view.cfg.allow_absolute_inside_root = true;
    EaParsedPath parsed;
    if (ea_parse_path(&absolute_view, interp, &parsed) !=
        WUBU_OS_EXEC_ALLOW_OK) {
        return WUBU_OS_EXEC_ALLOW_EINTERP;
    }
    if (!parsed.absolute) return WUBU_OS_EXEC_ALLOW_EINTERP;

    int interp_fd = -1;
    struct stat interp_stat;
    if (ea_walk_path(exec, parsed.relative, &interp_fd, &interp_stat) !=
        WUBU_OS_EXEC_ALLOW_OK) {
        if (interp_fd >= 0) (void)close(interp_fd);
        return WUBU_OS_EXEC_ALLOW_EINTERP;
    }
    if (!ea_find_allow(exec, parsed.relative, NULL)) {
        (void)close(interp_fd);
        return WUBU_OS_EXEC_ALLOW_EINTERP;
    }
    /* Nested "#!" interpreters are not supported: fail closed. */
    char nested[WUBU_OS_EXEC_ALLOW_REASON_MAX];
    int nested_kind = ea_shebang_interpreter(interp_fd, nested, sizeof(nested));
    (void)close(interp_fd);
    if (nested_kind != 0) return WUBU_OS_EXEC_ALLOW_EINTERP;
    return WUBU_OS_EXEC_ALLOW_OK;
}

/* ------------------------------------------------------------------------- */
/* Resolution core + deterministic training trace                            */
/* ------------------------------------------------------------------------- */

static int ea_resolve_impl(WuBuOSExecAllow *exec, const char *requested,
                           WuBuOSExecAllowDecision *res, int *out_fd)
{
    memset(res, 0, sizeof(*res));
    res->status = WUBU_OS_EXEC_ALLOW_OK;

    if (!exec || !exec->ready || requested == NULL) {
        ea_mark_denied(res, WUBU_OS_EXEC_ALLOW_EINVAL);
        return res->status;
    }
    size_t req_len = strlen(requested);
    if (req_len > (size_t)exec->cfg.max_path_bytes ||
        req_len >= sizeof(res->requested)) {
        ea_mark_denied(res, WUBU_OS_EXEC_ALLOW_EBUDGET);
        return res->status;
    }
    memcpy(res->requested, requested, req_len + 1u);
    res->absolute_input = (requested[0] == '/');

    EaParsedPath parsed;
    int st = ea_parse_path(exec, requested, &parsed);
    if (st != WUBU_OS_EXEC_ALLOW_OK) {
        ea_mark_denied(res, st);
        return st;
    }
    memcpy(res->relative, parsed.relative, parsed.relative_len + 1u);

    int fd = -1;
    struct stat stbuf;
    st = ea_walk_path(exec, parsed.relative, &fd, &stbuf);
    if (st != WUBU_OS_EXEC_ALLOW_OK) {
        if (fd >= 0) (void)close(fd);
        ea_mark_denied(res, st);
        return st;
    }

    size_t total = exec->root_len + 1u + parsed.relative_len;
    if (total >= sizeof(res->resolved)) {
        if (fd >= 0) (void)close(fd);
        ea_mark_denied(res, WUBU_OS_EXEC_ALLOW_EBUDGET);
        return res->status;
    }
    memcpy(res->resolved, exec->root_real, exec->root_len);
    res->resolved[exec->root_len] = '/';
    memcpy(res->resolved + exec->root_len + 1u, parsed.relative,
           parsed.relative_len + 1u);

    uint32_t index = 0u;
    if (!ea_find_allow(exec, parsed.relative, &index)) {
        if (fd >= 0) (void)close(fd);
        ea_mark_denied(res, WUBU_OS_EXEC_ALLOW_ENOTALLOWED);
        return WUBU_OS_EXEC_ALLOW_ENOTALLOWED;
    }

    if (fd >= 0) {
        int irc = ea_check_script_interpreter(exec, fd);
        if (irc != WUBU_OS_EXEC_ALLOW_OK) {
            (void)close(fd);
            ea_mark_denied(res, irc);
            return irc;
        }
    }

    res->allow_matched = true;
    res->allow_index = index;
    res->allowed = true;
    res->status = WUBU_OS_EXEC_ALLOW_OK;
    ea_copy_string(res->reason, sizeof(res->reason),
                   ea_status_reason(WUBU_OS_EXEC_ALLOW_OK));

    if (out_fd) {
        *out_fd = fd;
    } else if (fd >= 0) {
        (void)close(fd);
    }
    return WUBU_OS_EXEC_ALLOW_OK;
}

static uint64_t ea_path_digest(const WuBuOSExecAllowDecision *res)
{
    uint64_t hash = ea_fnv_offset();
    hash = ea_fnv_mix_bytes(hash, res->requested, strlen(res->requested));
    hash = ea_fnv_mix_u64(hash, 0x1fu);
    hash = ea_fnv_mix_bytes(hash, res->relative, strlen(res->relative));
    return hash;
}

static void ea_record(WuBuOSExecAllow *exec,
                      const WuBuOSExecAllowDecision *res)
{
    if (!exec) return;

    if (res->allowed) {
        exec->stats.allowed++;
    } else {
        exec->stats.denied++;
        switch (res->status) {
        case WUBU_OS_EXEC_ALLOW_ETRAVERSAL:
            exec->stats.denied_traversal++;
            break;
        case WUBU_OS_EXEC_ALLOW_EOUTSIDE:
            exec->stats.denied_outside++;
            break;
        case WUBU_OS_EXEC_ALLOW_ESYMLINK:
            exec->stats.denied_symlink++;
            break;
        case WUBU_OS_EXEC_ALLOW_ENOTALLOWED:
            exec->stats.denied_not_allowed++;
            break;
        case WUBU_OS_EXEC_ALLOW_ENOTFOUND:
            exec->stats.denied_not_found++;
            break;
        case WUBU_OS_EXEC_ALLOW_ENOTREG:
            exec->stats.denied_not_regular++;
            break;
        case WUBU_OS_EXEC_ALLOW_ENOTEXEC:
            exec->stats.denied_not_exec++;
            break;
        default:
            exec->stats.denied_other++;
            break;
        }
    }

    uint64_t path_digest = ea_path_digest(res);
    uint64_t seq = ++exec->trace_seq;
    uint64_t chain = exec->chain;
    chain = ea_fnv_mix_u64(chain, seq);
    chain = ea_fnv_mix_u64(chain, (uint64_t)(uint32_t)res->status);
    chain = ea_fnv_mix_u64(chain, res->allowed ? 1u : 0u);
    chain = ea_fnv_mix_u64(chain, res->allow_matched ? 1u : 0u);
    chain = ea_fnv_mix_u64(chain, path_digest);
    exec->chain = chain;

    if (exec->trace_cap == 0u || exec->traces == NULL) return;
    if (exec->trace_count >= exec->trace_cap) {
        exec->stats.trace_dropped++;
        return;
    }

    WuBuOSExecAllowTrace *trace = &exec->traces[exec->trace_count];
    memset(trace, 0, sizeof(*trace));
    trace->seq = seq;
    trace->allowed = res->allowed;
    trace->status = res->status;
    trace->absolute_input = res->absolute_input;
    trace->allow_matched = res->allow_matched;
    trace->allow_index = res->allow_index;
    trace->path_digest = path_digest;
    trace->chain_hash = chain;
    ea_copy_string(trace->requested, sizeof(trace->requested), res->requested);
    ea_copy_string(trace->relative, sizeof(trace->relative), res->relative);
    ea_copy_string(trace->resolved, sizeof(trace->resolved), res->resolved);
    ea_copy_string(trace->reason, sizeof(trace->reason), res->reason);
    exec->trace_count++;
    exec->stats.trace_records++;
}

/* ------------------------------------------------------------------------- */
/* Public configuration / lifecycle                                          */
/* ------------------------------------------------------------------------- */

void wubu_os_exec_allow_default_config(WuBuOSExecAllowCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_path_bytes = WUBU_OS_EXEC_ALLOW_PATH_MAX - 1u;
    cfg->max_components = 64u;
    cfg->max_allow_entries = 64u;
    cfg->trace_capacity = 256u;
    cfg->seed = 0x9e3779b97f4a7c15ull;
    cfg->allow_absolute_inside_root = true;
}

int wubu_os_exec_allow_validate_config(const WuBuOSExecAllowCfg *cfg)
{
    if (!cfg) return WUBU_OS_EXEC_ALLOW_ECONFIG;
    const void *nul = memchr(cfg->root, '\0', sizeof(cfg->root));
    if (!nul) return WUBU_OS_EXEC_ALLOW_ECONFIG;
    size_t root_len = (size_t)((const char *)nul - cfg->root);
    if (root_len == 0u) return WUBU_OS_EXEC_ALLOW_ECONFIG;
    if (cfg->max_path_bytes == 0u ||
        cfg->max_path_bytes >= WUBU_OS_EXEC_ALLOW_PATH_MAX) {
        return WUBU_OS_EXEC_ALLOW_ECONFIG;
    }
    if (cfg->max_components == 0u) return WUBU_OS_EXEC_ALLOW_ECONFIG;
    if (cfg->max_allow_entries == 0u) return WUBU_OS_EXEC_ALLOW_ECONFIG;
    if (cfg->trace_capacity > (1u << 20)) return WUBU_OS_EXEC_ALLOW_ECONFIG;
    return WUBU_OS_EXEC_ALLOW_OK;
}

int wubu_os_exec_allow_init(WuBuOSExecAllow *exec,
                            const WuBuOSExecAllowCfg *cfg)
{
    if (!exec || !cfg) return WUBU_OS_EXEC_ALLOW_EINVAL;
    memset(exec, 0, sizeof(*exec));
    exec->root_fd = -1;

    int rc = wubu_os_exec_allow_validate_config(cfg);
    if (rc != WUBU_OS_EXEC_ALLOW_OK) return rc;

    char *canonical = realpath(cfg->root, NULL);
    if (!canonical) return WUBU_OS_EXEC_ALLOW_ECONFIG;
    size_t root_len = strlen(canonical);
    if (root_len == 0u || root_len >= sizeof(exec->root_real) ||
        root_len > (size_t)cfg->max_path_bytes) {
        free(canonical);
        return WUBU_OS_EXEC_ALLOW_ECONFIG;
    }

    int fd = open(canonical, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        free(canonical);
        return WUBU_OS_EXEC_ALLOW_ECONFIG;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
        (void)close(fd);
        free(canonical);
        return WUBU_OS_EXEC_ALLOW_ECONFIG;
    }

    exec->cfg = *cfg;
    memcpy(exec->root_real, canonical, root_len + 1u);
    exec->root_len = root_len;
    exec->root_fd = fd;
    free(canonical);

    exec->allow = calloc((size_t)exec->cfg.max_allow_entries,
                         sizeof(*exec->allow));
    if (!exec->allow) {
        (void)close(exec->root_fd);
        exec->root_fd = -1;
        return WUBU_OS_EXEC_ALLOW_ENOMEM;
    }
    exec->allow_cap = exec->cfg.max_allow_entries;

    if (exec->cfg.trace_capacity > 0u) {
        exec->traces = calloc((size_t)exec->cfg.trace_capacity,
                              sizeof(*exec->traces));
        if (!exec->traces) {
            free(exec->allow);
            exec->allow = NULL;
            (void)close(exec->root_fd);
            exec->root_fd = -1;
            return WUBU_OS_EXEC_ALLOW_ENOMEM;
        }
        exec->trace_cap = (size_t)exec->cfg.trace_capacity;
    }

    exec->trace_count = 0u;
    exec->trace_seq = 0u;
    exec->chain = ea_fnv_mix_u64(ea_fnv_offset(), exec->cfg.seed);
    exec->ready = true;
    return WUBU_OS_EXEC_ALLOW_OK;
}

void wubu_os_exec_allow_destroy(WuBuOSExecAllow *exec)
{
    if (!exec) return;
    if (exec->ready && exec->root_fd >= 0) {
        (void)close(exec->root_fd);
    }
    free(exec->allow);
    free(exec->traces);
    memset(exec, 0, sizeof(*exec));
    exec->root_fd = -1;
}

/* ------------------------------------------------------------------------- */
/* Allow list                                                                */
/* ------------------------------------------------------------------------- */

int wubu_os_exec_allow_add(WuBuOSExecAllow *exec, const char *path)
{
    if (!exec || !exec->ready || !path) return WUBU_OS_EXEC_ALLOW_EINVAL;

    EaParsedPath parsed;
    int st = ea_parse_path(exec, path, &parsed);
    if (st != WUBU_OS_EXEC_ALLOW_OK) return st;
    if (ea_find_allow(exec, parsed.relative, NULL)) {
        return WUBU_OS_EXEC_ALLOW_OK;
    }
    if (exec->allow_count >= exec->allow_cap) {
        return WUBU_OS_EXEC_ALLOW_EFULL;
    }
    memcpy(exec->allow[exec->allow_count].path, parsed.relative,
           parsed.relative_len + 1u);
    exec->allow_count++;
    return WUBU_OS_EXEC_ALLOW_OK;
}

uint32_t wubu_os_exec_allow_count(const WuBuOSExecAllow *exec)
{
    if (!exec) return 0u;
    return exec->allow_count;
}

/* ------------------------------------------------------------------------- */
/* Public authorization / launch                                             */
/* ------------------------------------------------------------------------- */

int wubu_os_exec_allow_check(WuBuOSExecAllow *exec, const char *requested,
                             WuBuOSExecAllowDecision *out)
{
    if (!exec) return WUBU_OS_EXEC_ALLOW_EINVAL;
    WuBuOSExecAllowDecision local;
    WuBuOSExecAllowDecision *dst = out ? out : &local;
    exec->stats.checks++;
    int rc = ea_resolve_impl(exec, requested, dst, NULL);
    ea_record(exec, dst);
    return rc;
}

int wubu_os_exec_allow_authorize_fd(WuBuOSExecAllow *exec,
                                    const char *requested,
                                    WuBuOSExecAllowDecision *out,
                                    int *out_fd)
{
    if (out_fd) *out_fd = -1;
    if (!exec) return WUBU_OS_EXEC_ALLOW_EINVAL;

    WuBuOSExecAllowDecision local;
    WuBuOSExecAllowDecision *dst = out ? out : &local;
    exec->stats.checks++;
    int fd = -1;
    int rc = ea_resolve_impl(exec, requested, dst, &fd);
    if (rc == WUBU_OS_EXEC_ALLOW_OK) {
        exec->stats.opened_fds++;
        if (out_fd) {
            *out_fd = fd;
        } else {
            (void)close(fd);
        }
    } else if (fd >= 0) {
        (void)close(fd);
    }
    ea_record(exec, dst);
    return rc;
}

static int ea_deny_without_check(WuBuOSExecAllow *exec,
                                 WuBuOSExecAllowDecision *out, int status)
{
    WuBuOSExecAllowDecision local;
    WuBuOSExecAllowDecision *dst = out ? out : &local;
    memset(dst, 0, sizeof(*dst));
    ea_mark_denied(dst, status);
    if (exec) {
        exec->stats.checks++;
        ea_record(exec, dst);
    }
    return status;
}

int wubu_os_exec_allow_spawn(WuBuOSExecAllow *exec,
                             const char *requested,
                             char *const argv[],
                             char *const envp[],
                             WuBuOSExecAllowDecision *out,
                             int *out_exit_status)
{
    if (out_exit_status) *out_exit_status = -1;
    if (!exec || !requested || !argv || !argv[0]) {
        return ea_deny_without_check(exec, out, WUBU_OS_EXEC_ALLOW_EINVAL);
    }

    int fd = -1;
    WuBuOSExecAllowDecision local;
    WuBuOSExecAllowDecision *dst = out ? out : &local;
    int rc = wubu_os_exec_allow_authorize_fd(exec, requested, dst, &fd);
    if (rc != WUBU_OS_EXEC_ALLOW_OK) return rc;

    pid_t pid = fork();
    if (pid < 0) {
        (void)close(fd);
        return WUBU_OS_EXEC_ALLOW_EEXEC;
    }
    if (pid == 0) {
        /* Interpreters need the authorized script descriptor across exec. */
        (void)fcntl(fd, F_SETFD, 0);
        static char *empty_envp[] = { NULL };
        fexecve(fd, argv, envp ? envp : empty_envp);
        _exit(127);
    }
    (void)close(fd);

    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited < 0) return WUBU_OS_EXEC_ALLOW_EEXEC;

    exec->stats.spawned++;
    int code = -1;
    bool exited_zero = false;
    if (WIFEXITED(status)) {
        code = WEXITSTATUS(status);
        exited_zero = (code == 0);
    } else if (WIFSIGNALED(status)) {
        code = -WTERMSIG(status);
    }
    if (out_exit_status) *out_exit_status = code;
    return exited_zero ? WUBU_OS_EXEC_ALLOW_OK : WUBU_OS_EXEC_ALLOW_EEXEC;
}

/* ------------------------------------------------------------------------- */
/* Training traces                                                           */
/* ------------------------------------------------------------------------- */

size_t wubu_os_exec_allow_trace_count(const WuBuOSExecAllow *exec)
{
    if (!exec) return 0u;
    return exec->trace_count;
}

int wubu_os_exec_allow_trace_get(const WuBuOSExecAllow *exec, size_t index,
                                 WuBuOSExecAllowTrace *out)
{
    if (!exec || !out || !exec->traces || index >= exec->trace_count) {
        return WUBU_OS_EXEC_ALLOW_EINVAL;
    }
    *out = exec->traces[index];
    return WUBU_OS_EXEC_ALLOW_OK;
}

uint64_t wubu_os_exec_allow_trace_seq(const WuBuOSExecAllow *exec)
{
    if (!exec) return 0u;
    return exec->trace_seq;
}

uint64_t wubu_os_exec_allow_trace_digest(const WuBuOSExecAllow *exec)
{
    if (!exec) return 0u;
    uint64_t hash = exec->chain;
    hash = ea_fnv_mix_u64(hash, exec->stats.checks);
    hash = ea_fnv_mix_u64(hash, (uint64_t)exec->trace_count);
    return hash;
}
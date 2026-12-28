/*
 * wubu_os_mkdir.c -- Harness-mediated directory creation policy for WuBuOS.
 *
 * See include/wubu_os_mkdir.h and docs/WUBUOS_MKDIR.md.
 */
#include "wubu_os_mkdir.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX WUBU_OS_MKDIR_PATH_MAX
#endif

#define WUBU_OS_MKDIR_NAME_MAX 255u

/* ==========================================================================
 * Small deterministic helpers
 * ========================================================================== */

static void mkdir_copy_str(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t len = strlen(src);
    if (len >= cap) len = cap - 1u;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static uint64_t fnv1a_update(uint64_t hash, const void *data, size_t len)
{
    const unsigned char *bytes = (const unsigned char *)data;
    for (size_t i = 0u; i < len; i++) {
        hash ^= (uint64_t)bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static uint64_t decision_digest(uint64_t previous, const WuBuOSMkdirDecision *d)
{
    uint64_t hash = previous;
    unsigned char flags[3];
    flags[0] = d->verdict;
    flags[1] = d->reason;
    flags[2] = d->existed ? 1u : 0u;
    hash = fnv1a_update(hash, &d->seq, sizeof(d->seq));
    hash = fnv1a_update(hash, &d->requested_mode, sizeof(d->requested_mode));
    hash = fnv1a_update(hash, &d->effective_mode, sizeof(d->effective_mode));
    hash = fnv1a_update(hash, flags, sizeof(flags));
    hash = fnv1a_update(hash, d->view_id, sizeof(d->view_id));
    hash = fnv1a_update(hash, d->path, sizeof(d->path));
    return hash;
}

static int write_all(int fd, const char *buf, size_t len)
{
    size_t done = 0u;
    while (done < len) {
        ssize_t n = write(fd, buf + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static size_t json_escape(char *dst, size_t cap, const char *src)
{
    size_t out = 0u;
    if (!dst || cap == 0u) return 0u;
    for (const unsigned char *p = (const unsigned char *)src; p && *p; p++) {
        const char *rep = NULL;
        char buf[8];
        switch (*p) {
        case '"': rep = "\\\""; break;
        case '\\': rep = "\\\\"; break;
        case '\b': rep = "\\b"; break;
        case '\f': rep = "\\f"; break;
        case '\n': rep = "\\n"; break;
        case '\r': rep = "\\r"; break;
        case '\t': rep = "\\t"; break;
        default:
            if (*p < 0x20u) {
                (void)snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)*p);
                rep = buf;
            }
            break;
        }
        size_t rl = rep ? strlen(rep) : 1u;
        if (out + rl + 1u > cap) break;
        if (rep) memcpy(dst + out, rep, rl);
        else dst[out] = (char)*p;
        out += rl;
    }
    dst[out] = '\0';
    return out;
}

/* ==========================================================================
 * Configuration and status mapping
 * ========================================================================== */

void wubu_os_mkdir_default_cfg(WuBuOSMkdirConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    mkdir_copy_str(cfg->view_id, sizeof(cfg->view_id), "default");
    cfg->mode_ceiling = 0750u;
    cfg->forbidden_mode_bits = WUBU_OS_MKDIR_MODE_SETUID |
                               WUBU_OS_MKDIR_MODE_SETGID |
                               WUBU_OS_MKDIR_MODE_WORLD_WRITE;
    cfg->trace_capacity = 64u;
    cfg->allow_existing = false;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
}

int wubu_os_mkdir_validate_cfg(const WuBuOSMkdirConfig *cfg)
{
    if (!cfg) return WUBU_OS_MKDIR_EINVAL;
    if (cfg->view_root[0] == '\0') return WUBU_OS_MKDIR_EINVAL;
    if (strlen(cfg->view_root) >= WUBU_OS_MKDIR_PATH_MAX) return WUBU_OS_MKDIR_EINVAL;
    if (cfg->trace_capacity == 0u ||
        cfg->trace_capacity > WUBU_OS_MKDIR_TRACE_MAX_CAP) {
        return WUBU_OS_MKDIR_EINVAL;
    }
    if ((cfg->mode_ceiling & ~WUBU_OS_MKDIR_MODE_PERM_MASK) != 0u) {
        return WUBU_OS_MKDIR_EINVAL;
    }
    if ((cfg->mode_ceiling & (WUBU_OS_MKDIR_MODE_SETUID |
                             WUBU_OS_MKDIR_MODE_SETGID)) != 0u) {
        return WUBU_OS_MKDIR_EINVAL;
    }
    if ((cfg->mode_ceiling & cfg->forbidden_mode_bits) != 0u) {
        return WUBU_OS_MKDIR_EINVAL;
    }
    if ((cfg->forbidden_mode_bits & ~WUBU_OS_MKDIR_MODE_PERM_MASK) != 0u) {
        return WUBU_OS_MKDIR_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_MKDIR_EINVAL;
    }
    if (cfg->journal_enabled &&
        strlen(cfg->journal_path) >= WUBU_OS_MKDIR_PATH_MAX) {
        return WUBU_OS_MKDIR_EINVAL;
    }
    return WUBU_OS_MKDIR_OK;
}

static int status_from_reason(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_MKDIR_REASON_INVALID_PATH:
        return WUBU_OS_MKDIR_EINVAL;
    case WUBU_OS_MKDIR_REASON_OUTSIDE_VIEW:
        return WUBU_OS_MKDIR_EOUTSIDE;
    case WUBU_OS_MKDIR_REASON_SYMLINK_ESCAPE:
        return WUBU_OS_MKDIR_ESYMLINK;
    case WUBU_OS_MKDIR_REASON_FORBIDDEN_MODE:
    case WUBU_OS_MKDIR_REASON_MODE_CEILING:
    case WUBU_OS_MKDIR_REASON_INHERITED_MODE:
        return WUBU_OS_MKDIR_EMODE;
    case WUBU_OS_MKDIR_REASON_ALREADY_EXISTS:
        return WUBU_OS_MKDIR_EEXIST;
    case WUBU_OS_MKDIR_REASON_SYSTEM_ERROR:
        return WUBU_OS_MKDIR_ESYSTEM;
    case WUBU_OS_MKDIR_REASON_NOT_READY:
        return WUBU_OS_MKDIR_ENOTREADY;
    default:
        return WUBU_OS_MKDIR_EINVAL;
    }
}

const char *wubu_os_mkdir_verdict_name(uint8_t verdict)
{
    return verdict == WUBU_OS_MKDIR_VERDICT_ALLOW ? "allow" : "deny";
}

const char *wubu_os_mkdir_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_MKDIR_REASON_CREATED: return "created";
    case WUBU_OS_MKDIR_REASON_EXISTING: return "existing";
    case WUBU_OS_MKDIR_REASON_INVALID_PATH: return "invalid_path";
    case WUBU_OS_MKDIR_REASON_OUTSIDE_VIEW: return "outside_view";
    case WUBU_OS_MKDIR_REASON_SYMLINK_ESCAPE: return "symlink_escape";
    case WUBU_OS_MKDIR_REASON_FORBIDDEN_MODE: return "forbidden_mode";
    case WUBU_OS_MKDIR_REASON_MODE_CEILING: return "mode_ceiling";
    case WUBU_OS_MKDIR_REASON_ALREADY_EXISTS: return "already_exists";
    case WUBU_OS_MKDIR_REASON_INHERITED_MODE: return "inherited_mode";
    case WUBU_OS_MKDIR_REASON_SYSTEM_ERROR: return "system_error";
    case WUBU_OS_MKDIR_REASON_NOT_READY: return "not_ready";
    default: return "unknown";
    }
}

/* ==========================================================================
 * Decision trace + journal
 * ========================================================================== */

static void journal_record(WuBuOSMkdirPolicy *policy,
                           const WuBuOSMkdirDecision *d)
{
    if (policy->journal_fd < 0) return;
    char escaped_view[WUBU_OS_MKDIR_VIEW_ID_MAX * 2u + 2u];
    char escaped_path[WUBU_OS_MKDIR_PATH_MAX * 2u + 2u];
    (void)json_escape(escaped_view, sizeof(escaped_view), d->view_id);
    (void)json_escape(escaped_path, sizeof(escaped_path), d->path);
    char line[WUBU_OS_MKDIR_PATH_MAX * 2u + 1024u];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%" PRIu64 ",\"view\":\"%s\",\"path\":\"%s\","
                     "\"mode\":%u,\"effective\":%u,\"verdict\":\"%s\","
                     "\"reason\":\"%s\",\"existed\":%s,"
                     "\"digest\":\"%016" PRIx64 "\"}\n",
                     d->seq, escaped_view, escaped_path,
                     (unsigned)d->requested_mode, (unsigned)d->effective_mode,
                     wubu_os_mkdir_verdict_name(d->verdict),
                     wubu_os_mkdir_reason_name(d->reason),
                     d->existed ? "true" : "false", d->digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        policy->stats.journal_write_failures++;
        return;
    }
    if (write_all(policy->journal_fd, line, (size_t)n) != 0) {
        policy->stats.journal_write_failures++;
        return;
    }
    if (policy->cfg.sync_on_write) {
        (void)fsync(policy->journal_fd);
    }
    policy->stats.journal_records++;
}

static void record_decision(WuBuOSMkdirPolicy *policy, const char *path,
                            uint32_t requested_mode, uint32_t effective_mode,
                            bool existed, uint8_t verdict, uint8_t reason)
{
    WuBuOSMkdirDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = ++policy->seq;
    d.requested_mode = requested_mode;
    d.effective_mode = effective_mode;
    d.verdict = verdict;
    d.reason = reason;
    d.existed = existed;
    mkdir_copy_str(d.view_id, sizeof(d.view_id), policy->cfg.view_id);
    mkdir_copy_str(d.path, sizeof(d.path), path);
    d.digest = decision_digest(policy->chain_digest, &d);
    policy->chain_digest = d.digest;
    policy->stats.chain_digest = d.digest;
    policy->stats.trace_records++;
    if (policy->trace && policy->trace_capacity > 0u) {
        policy->trace[policy->trace_head] = d;
        policy->trace_head = (policy->trace_head + 1u) % policy->trace_capacity;
        if (policy->trace_count < policy->trace_capacity) {
            policy->trace_count++;
        }
    }
    journal_record(policy, &d);
}

static int deny_decision(WuBuOSMkdirPolicy *policy, const char *path,
                         uint32_t requested_mode, uint32_t effective_mode,
                         bool existed, uint8_t reason)
{
    policy->stats.denied++;
    switch (reason) {
    case WUBU_OS_MKDIR_REASON_OUTSIDE_VIEW:
        policy->stats.outside_denied++;
        break;
    case WUBU_OS_MKDIR_REASON_SYMLINK_ESCAPE:
        policy->stats.symlink_escape_denied++;
        break;
    case WUBU_OS_MKDIR_REASON_FORBIDDEN_MODE:
        policy->stats.forbidden_mode_denied++;
        break;
    case WUBU_OS_MKDIR_REASON_MODE_CEILING:
        policy->stats.ceiling_denied++;
        break;
    case WUBU_OS_MKDIR_REASON_INVALID_PATH:
        policy->stats.invalid_path_denied++;
        break;
    case WUBU_OS_MKDIR_REASON_ALREADY_EXISTS:
        policy->stats.exists_denied++;
        break;
    case WUBU_OS_MKDIR_REASON_INHERITED_MODE:
        policy->stats.inherited_mode_denied++;
        break;
    case WUBU_OS_MKDIR_REASON_SYSTEM_ERROR:
        policy->stats.system_errors++;
        break;
    default:
        break;
    }
    record_decision(policy, path, requested_mode, effective_mode, existed,
                    WUBU_OS_MKDIR_VERDICT_DENY, reason);
    return status_from_reason(reason);
}

/* ==========================================================================
 * Path + mode validation and confinement
 * ========================================================================== */

static uint8_t validate_path(const char *path)
{
    if (!path || path[0] == '\0') {
        return WUBU_OS_MKDIR_REASON_INVALID_PATH;
    }
    size_t len = strlen(path);
    if (len >= WUBU_OS_MKDIR_PATH_MAX) {
        return WUBU_OS_MKDIR_REASON_INVALID_PATH;
    }
    if (path[0] == '/') {
        return WUBU_OS_MKDIR_REASON_OUTSIDE_VIEW;
    }
    if (path[len - 1u] == '/') {
        return WUBU_OS_MKDIR_REASON_INVALID_PATH;
    }
    const char *cursor = path;
    while (*cursor) {
        const char *slash = strchr(cursor, '/');
        size_t comp_len = slash ? (size_t)(slash - cursor) : strlen(cursor);
        if (comp_len == 0u || comp_len > WUBU_OS_MKDIR_NAME_MAX) {
            return WUBU_OS_MKDIR_REASON_INVALID_PATH;
        }
        if (comp_len == 1u && cursor[0] == '.') {
            return WUBU_OS_MKDIR_REASON_INVALID_PATH;
        }
        if (comp_len == 2u && cursor[0] == '.' && cursor[1] == '.') {
            return WUBU_OS_MKDIR_REASON_OUTSIDE_VIEW;
        }
        if (!slash) break;
        cursor = slash + 1;
    }
    return WUBU_OS_MKDIR_REASON_COUNT;
}

static uint8_t validate_mode(const WuBuOSMkdirConfig *cfg, uint32_t mode)
{
    if ((mode & cfg->forbidden_mode_bits) != 0u) {
        return WUBU_OS_MKDIR_REASON_FORBIDDEN_MODE;
    }
    if ((mode & ~cfg->mode_ceiling) != 0u) {
        return WUBU_OS_MKDIR_REASON_MODE_CEILING;
    }
    return WUBU_OS_MKDIR_REASON_COUNT;
}

static uint8_t validate_actual_mode(const WuBuOSMkdirConfig *cfg,
                                    uint32_t actual)
{
    if ((actual & cfg->forbidden_mode_bits) != 0u) {
        return WUBU_OS_MKDIR_REASON_INHERITED_MODE;
    }
    if ((actual & ~cfg->mode_ceiling) != 0u) {
        return WUBU_OS_MKDIR_REASON_INHERITED_MODE;
    }
    return WUBU_OS_MKDIR_REASON_COUNT;
}

static int open_component(int dirfd, const char *component, uint8_t *reason)
{
    int fd = openat(dirfd, component,
                    O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd >= 0) return fd;
    int err = errno;
    struct stat st;
    if (err == ELOOP ||
        (fstatat(dirfd, component, &st, AT_SYMLINK_NOFOLLOW) == 0 &&
         S_ISLNK(st.st_mode))) {
        *reason = WUBU_OS_MKDIR_REASON_SYMLINK_ESCAPE;
        return -ELOOP;
    }
    *reason = WUBU_OS_MKDIR_REASON_SYSTEM_ERROR;
    return -err;
}

static int open_parent_dir(const WuBuOSMkdirPolicy *policy, const char *path,
                           int *out_parent_fd, char *leaf_out,
                           size_t leaf_cap, uint8_t *out_reason)
{
    char buffer[WUBU_OS_MKDIR_PATH_MAX];
    size_t len = strlen(path);
    if (len >= sizeof(buffer)) {
        *out_reason = WUBU_OS_MKDIR_REASON_INVALID_PATH;
        return -EINVAL;
    }
    memcpy(buffer, path, len + 1u);
    char *slash = strrchr(buffer, '/');
    const char *leaf = slash ? slash + 1 : buffer;
    if (slash) *slash = '\0';

    if (strlen(leaf) >= leaf_cap) {
        *out_reason = WUBU_OS_MKDIR_REASON_INVALID_PATH;
        return -ENAMETOOLONG;
    }
    memcpy(leaf_out, leaf, strlen(leaf) + 1u);

    int current = openat(policy->root_fd, ".",
                         O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (current < 0) {
        *out_reason = WUBU_OS_MKDIR_REASON_SYSTEM_ERROR;
        return -errno;
    }
    if (slash) {
        char *cursor = buffer;
        while (*cursor) {
            char *next = strchr(cursor, '/');
            if (next) *next = '\0';
            int fd = open_component(current, cursor, out_reason);
            if (fd < 0) {
                int rc = fd;
                (void)close(current);
                return rc;
            }
            (void)close(current);
            current = fd;
            if (!next) break;
            cursor = next + 1;
        }
    }
    *out_parent_fd = current;
    return 0;
}

/* ==========================================================================
 * Lifecycle
 * ========================================================================== */

int wubu_os_mkdir_init(WuBuOSMkdirPolicy *policy,
                       const WuBuOSMkdirConfig *cfg)
{
    if (!policy || !cfg) return WUBU_OS_MKDIR_EINVAL;
    memset(policy, 0, sizeof(*policy));
    policy->root_fd = -1;
    policy->journal_fd = -1;
    int vrc = wubu_os_mkdir_validate_cfg(cfg);
    if (vrc != WUBU_OS_MKDIR_OK) return vrc;
    policy->cfg = *cfg;

    if (strlen(cfg->view_root) >= sizeof(policy->view_real)) {
        return WUBU_OS_MKDIR_EINVAL;
    }
    mkdir_copy_str(policy->view_real, sizeof(policy->view_real),
                   cfg->view_root);

    policy->root_fd = open(policy->view_real,
                           O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (policy->root_fd < 0) {
        policy->root_fd = -1;
        return WUBU_OS_MKDIR_EIO;
    }
    struct stat st;
    if (fstat(policy->root_fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
        (void)close(policy->root_fd);
        policy->root_fd = -1;
        return WUBU_OS_MKDIR_EINVAL;
    }
    policy->trace_capacity = cfg->trace_capacity;
    policy->trace = calloc(cfg->trace_capacity, sizeof(*policy->trace));
    if (!policy->trace) {
        (void)close(policy->root_fd);
        policy->root_fd = -1;
        return WUBU_OS_MKDIR_ENOMEM;
    }
    if (cfg->journal_enabled) {
        policy->journal_fd = open(cfg->journal_path,
                                  O_CREAT | O_WRONLY | O_APPEND | O_CLOEXEC,
                                  0600);
        if (policy->journal_fd < 0) {
            policy->journal_fd = -1;
            free(policy->trace);
            policy->trace = NULL;
            (void)close(policy->root_fd);
            policy->root_fd = -1;
            return WUBU_OS_MKDIR_EIO;
        }
    }
    policy->ready = true;
    return WUBU_OS_MKDIR_OK;
}

void wubu_os_mkdir_destroy(WuBuOSMkdirPolicy *policy)
{
    if (!policy) return;
    if (policy->journal_fd >= 0) {
        (void)close(policy->journal_fd);
        policy->journal_fd = -1;
    }
    if (policy->root_fd >= 0) {
        (void)close(policy->root_fd);
        policy->root_fd = -1;
    }
    free(policy->trace);
    policy->trace = NULL;
    policy->trace_count = 0u;
    policy->trace_head = 0u;
    policy->trace_capacity = 0u;
    policy->ready = false;
}

/* ==========================================================================
 * Policy decision: create a directory inside the allowed view
 * ========================================================================== */

int wubu_os_mkdir(WuBuOSMkdirPolicy *policy, const char *path,
                  uint32_t mode, uint32_t *out_effective_mode)
{
    if (out_effective_mode) *out_effective_mode = 0u;
    if (!policy || !policy->ready) {
        if (policy) {
            policy->stats.attempts++;
            policy->stats.denied++;
            policy->stats.not_ready_denied++;
        }
        return WUBU_OS_MKDIR_ENOTREADY;
    }

    policy->stats.attempts++;
    const char *safe_path = path ? path : "";

    uint8_t reason = validate_path(safe_path);
    if (reason != WUBU_OS_MKDIR_REASON_COUNT) {
        return deny_decision(policy, safe_path, mode, 0u, false, reason);
    }
    reason = validate_mode(&policy->cfg, mode);
    if (reason != WUBU_OS_MKDIR_REASON_COUNT) {
        return deny_decision(policy, safe_path, mode, 0u, false, reason);
    }

    int parent_fd = -1;
    char leaf[WUBU_OS_MKDIR_NAME_MAX + 1u];
    uint8_t open_reason = WUBU_OS_MKDIR_REASON_SYSTEM_ERROR;
    int open_rc = open_parent_dir(policy, safe_path, &parent_fd, leaf,
                                  sizeof(leaf), &open_reason);
    if (open_rc < 0) {
        return deny_decision(policy, safe_path, mode, 0u, false, open_reason);
    }

    struct stat existing;
    if (fstatat(parent_fd, leaf, &existing, AT_SYMLINK_NOFOLLOW) == 0) {
        if (policy->cfg.allow_existing &&
            !S_ISLNK(existing.st_mode) && S_ISDIR(existing.st_mode)) {
            (void)close(parent_fd);
            policy->stats.allowed++;
            policy->stats.existing_allowed++;
            record_decision(policy, safe_path, mode,
                            (uint32_t)(existing.st_mode & WUBU_OS_MKDIR_MODE_PERM_MASK),
                            true, WUBU_OS_MKDIR_VERDICT_ALLOW,
                            WUBU_OS_MKDIR_REASON_EXISTING);
            if (out_effective_mode) {
                *out_effective_mode =
                    (uint32_t)(existing.st_mode & WUBU_OS_MKDIR_MODE_PERM_MASK);
            }
            return WUBU_OS_MKDIR_OK;
        }
        (void)close(parent_fd);
        return deny_decision(policy, safe_path, mode, 0u, true,
                             WUBU_OS_MKDIR_REASON_ALREADY_EXISTS);
    }

    if (mkdirat(parent_fd, leaf, (mode_t)mode) != 0) {
        int err = errno;
        (void)close(parent_fd);
        if (err == EEXIST) {
            return deny_decision(policy, safe_path, mode, 0u, true,
                                 WUBU_OS_MKDIR_REASON_ALREADY_EXISTS);
        }
        return deny_decision(policy, safe_path, mode, 0u, false,
                             WUBU_OS_MKDIR_REASON_SYSTEM_ERROR);
    }

    struct stat created;
    if (fstatat(parent_fd, leaf, &created, AT_SYMLINK_NOFOLLOW) != 0 ||
        !S_ISDIR(created.st_mode)) {
        (void)unlinkat(parent_fd, leaf, AT_REMOVEDIR);
        (void)close(parent_fd);
        return deny_decision(policy, safe_path, mode, 0u, false,
                             WUBU_OS_MKDIR_REASON_SYSTEM_ERROR);
    }
    uint32_t actual =
        (uint32_t)(created.st_mode & WUBU_OS_MKDIR_MODE_PERM_MASK);
    uint8_t actual_reason = validate_actual_mode(&policy->cfg, actual);
    if (actual_reason != WUBU_OS_MKDIR_REASON_COUNT) {
        (void)unlinkat(parent_fd, leaf, AT_REMOVEDIR);
        (void)close(parent_fd);
        return deny_decision(policy, safe_path, mode, actual, false,
                             actual_reason);
    }
    (void)close(parent_fd);

    policy->stats.allowed++;
    policy->stats.created++;
    record_decision(policy, safe_path, mode, actual, false,
                    WUBU_OS_MKDIR_VERDICT_ALLOW,
                    WUBU_OS_MKDIR_REASON_CREATED);
    if (out_effective_mode) *out_effective_mode = actual;
    return WUBU_OS_MKDIR_OK;
}

/* ==========================================================================
 * Introspection
 * ========================================================================== */

const WuBuOSMkdirDecision *
wubu_os_mkdir_trace_get(const WuBuOSMkdirPolicy *policy, uint32_t index)
{
    if (!policy || !policy->trace || policy->trace_capacity == 0u) return NULL;
    if (index >= policy->trace_count) return NULL;
    uint32_t oldest = (policy->trace_head + policy->trace_capacity -
                       policy->trace_count) % policy->trace_capacity;
    return &policy->trace[(oldest + index) % policy->trace_capacity];
}

uint32_t wubu_os_mkdir_trace_count(const WuBuOSMkdirPolicy *policy)
{
    return policy ? policy->trace_count : 0u;
}

uint64_t wubu_os_mkdir_trace_digest(const WuBuOSMkdirPolicy *policy)
{
    return policy ? policy->chain_digest : 0u;
}

void wubu_os_mkdir_stats(const WuBuOSMkdirPolicy *policy,
                         WuBuOSMkdirStats *out)
{
    if (!out) return;
    if (!policy) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = policy->stats;
}

int wubu_os_mkdir_status_json(FILE *f, const WuBuOSMkdirPolicy *policy)
{
    if (!f || !policy) return WUBU_OS_MKDIR_EINVAL;
    char view_id[WUBU_OS_MKDIR_VIEW_ID_MAX * 2u + 2u];
    char view_root[WUBU_OS_MKDIR_PATH_MAX * 2u + 2u];
    (void)json_escape(view_id, sizeof(view_id), policy->cfg.view_id);
    (void)json_escape(view_root, sizeof(view_root), policy->cfg.view_root);
    int n = fprintf(f,
                    "{\"ready\":%s,\"view_id\":\"%s\",\"view_root\":\"%s\","
                    "\"mode_ceiling\":%u,\"forbidden_mode_bits\":%u,"
                    "\"trace_count\":%u,\"trace_capacity\":%u,"
                    "\"chain_digest\":\"%016" PRIx64 "\",\"stats\":{"
                    "\"attempts\":%" PRIu64 ",\"allowed\":%" PRIu64 ","
                    "\"denied\":%" PRIu64 ",\"created\":%" PRIu64 ","
                    "\"existing_allowed\":%" PRIu64 ","
                    "\"outside_denied\":%" PRIu64 ","
                    "\"symlink_escape_denied\":%" PRIu64 ","
                    "\"forbidden_mode_denied\":%" PRIu64 ","
                    "\"ceiling_denied\":%" PRIu64 ","
                    "\"invalid_path_denied\":%" PRIu64 ","
                    "\"exists_denied\":%" PRIu64 ","
                    "\"inherited_mode_denied\":%" PRIu64 ","
                    "\"system_errors\":%" PRIu64 ","
                    "\"not_ready_denied\":%" PRIu64 ","
                    "\"journal_records\":%" PRIu64 ","
                    "\"journal_write_failures\":%" PRIu64 "}}\n",
                    policy->ready ? "true" : "false", view_id, view_root,
                    (unsigned)policy->cfg.mode_ceiling,
                    (unsigned)policy->cfg.forbidden_mode_bits,
                    policy->trace_count, policy->trace_capacity,
                    policy->chain_digest,
                    policy->stats.attempts, policy->stats.allowed,
                    policy->stats.denied, policy->stats.created,
                    policy->stats.existing_allowed,
                    policy->stats.outside_denied,
                    policy->stats.symlink_escape_denied,
                    policy->stats.forbidden_mode_denied,
                    policy->stats.ceiling_denied,
                    policy->stats.invalid_path_denied,
                    policy->stats.exists_denied,
                    policy->stats.inherited_mode_denied,
                    policy->stats.system_errors,
                    policy->stats.not_ready_denied,
                    policy->stats.journal_records,
                    policy->stats.journal_write_failures);
    if (n < 0) return WUBU_OS_MKDIR_EIO;
    return WUBU_OS_MKDIR_OK;
}

/* ==========================================================================
 * Built-in contract runner
 * ========================================================================== */

static bool join_path(char *out, size_t cap, const char *a, const char *b);

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *dir = opendir(path);
        if (!dir) return -1;
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 ||
                strcmp(ent->d_name, "..") == 0) {
                continue;
            }
            char child[WUBU_OS_MKDIR_PATH_MAX];
            if (!join_path(child, sizeof(child), path, ent->d_name)) {
                continue;
            }
            (void)rm_rf(child);
        }
        (void)closedir(dir);
        return rmdir(path);
    }
    return unlink(path);
}

static bool join_path(char *out, size_t cap, const char *a, const char *b)
{
    size_t al = strlen(a);
    size_t bl = strlen(b);
    if (cap == 0u || al + 1u + bl + 1u > cap) return false;
    memcpy(out, a, al);
    out[al] = '/';
    memcpy(out + al + 1u, b, bl);
    out[al + 1u + bl] = '\0';
    return true;
}

static bool path_exists(const char *path)
{
    struct stat st;
    return lstat(path, &st) == 0;
}

static int count_lines(const char *path, bool *has_allow, bool *has_deny,
                       bool *all_json)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char line[WUBU_OS_MKDIR_PATH_MAX * 2u + 1024u];
    int lines = 0;
    *has_allow = false;
    *has_deny = false;
    *all_json = true;
    while (fgets(line, sizeof(line), f)) {
        if (line[0] != '{') *all_json = false;
        if (strstr(line, "\"verdict\":\"allow\"")) *has_allow = true;
        if (strstr(line, "\"verdict\":\"deny\"")) *has_deny = true;
        lines++;
    }
    (void)fclose(f);
    return lines;
}

struct ContractState {
    WuBuOSMkdirContractReport *out;
    int failures;
};

#define CONTRACT_CHECK(state, cond, name) do { \
    (state)->out->contract_cases_total++; \
    if (cond) { \
        (state)->out->contract_cases_passed++; \
    } else { \
        (state)->failures++; \
        fprintf(stderr, "mkdir contract FAIL: %s\n", name); \
    } \
} while (0)

static uint64_t deterministic_sequence(const char *view_root)
{
    WuBuOSMkdirConfig cfg;
    wubu_os_mkdir_default_cfg(&cfg);
    mkdir_copy_str(cfg.view_root, sizeof(cfg.view_root), view_root);
    mkdir_copy_str(cfg.view_id, sizeof(cfg.view_id), "determinism");
    cfg.trace_capacity = 32u;
    WuBuOSMkdirPolicy policy;
    if (wubu_os_mkdir_init(&policy, &cfg) != WUBU_OS_MKDIR_OK) return 0u;
    uint32_t actual = 0u;
    (void)wubu_os_mkdir(&policy, "d", 0750u, &actual);
    (void)wubu_os_mkdir(&policy, "d", 0750u, &actual);
    (void)wubu_os_mkdir(&policy, "d/bad/child", 0750u, &actual);
    (void)wubu_os_mkdir(&policy, "../escape", 0750u, &actual);
    (void)wubu_os_mkdir(&policy, "w", 0777u, &actual);
    (void)wubu_os_mkdir(&policy, "s", 02750u, &actual);
    (void)wubu_os_mkdir(&policy, "c", 0751u, &actual);
    (void)wubu_os_mkdir(&policy, "", 0750u, &actual);
    uint64_t digest = wubu_os_mkdir_trace_digest(&policy);
    wubu_os_mkdir_destroy(&policy);
    return digest;
}

int wubu_os_mkdir_run_contract(const char *base_dir,
                               WuBuOSMkdirContractReport *out)
{
    if (!out || !base_dir || base_dir[0] == '\0') {
        return WUBU_OS_MKDIR_EINVAL;
    }
    memset(out, 0, sizeof(*out));
    struct ContractState state;
    state.out = out;
    state.failures = 0;

    char root_template[WUBU_OS_MKDIR_PATH_MAX];
    if (!join_path(root_template, sizeof(root_template), base_dir,
                   "wubuos_mkdir_contract_XXXXXX")) {
        return WUBU_OS_MKDIR_EINVAL;
    }
    char *root = mkdtemp(root_template);
    if (!root) return WUBU_OS_MKDIR_EIO;

    char view[WUBU_OS_MKDIR_PATH_MAX];
    char outside[WUBU_OS_MKDIR_PATH_MAX];
    char view_alt[WUBU_OS_MKDIR_PATH_MAX];
    char view_evil[WUBU_OS_MKDIR_PATH_MAX];
    bool setup_ok = join_path(view, sizeof(view), root, "view") &&
                    join_path(outside, sizeof(outside), root, "outside") &&
                    join_path(view_alt, sizeof(view_alt), root, "view_alt") &&
                    join_path(view_evil, sizeof(view_evil), root, "view_evil");
    if (setup_ok) {
        setup_ok = mkdir(view, 0750u) == 0 &&
                   mkdir(outside, 0750u) == 0 &&
                   mkdir(view_alt, 0750u) == 0 &&
                   mkdir(view_evil, 0750u) == 0;
    }
    if (!setup_ok) {
        (void)rm_rf(root);
        return WUBU_OS_MKDIR_EIO;
    }

    char link_escape[WUBU_OS_MKDIR_PATH_MAX];
    char link_inner[WUBU_OS_MKDIR_PATH_MAX];
    char journal_path[WUBU_OS_MKDIR_PATH_MAX];
    char sg_parent[WUBU_OS_MKDIR_PATH_MAX];
    (void)join_path(link_escape, sizeof(link_escape), view, "link_escape");
    (void)join_path(link_inner, sizeof(link_inner), view, "link_inner");
    (void)join_path(journal_path, sizeof(journal_path), root, "trace.ndjson");
    (void)join_path(sg_parent, sizeof(sg_parent), view, "sg_parent");
    int sym_rc_a = symlink(outside, link_escape);
    (void)sym_rc_a;

    WuBuOSMkdirConfig cfg;
    wubu_os_mkdir_default_cfg(&cfg);
    mkdir_copy_str(cfg.view_root, sizeof(cfg.view_root), view);
    mkdir_copy_str(cfg.view_id, sizeof(cfg.view_id), "contract");
    cfg.mode_ceiling = 0750u;
    cfg.forbidden_mode_bits = WUBU_OS_MKDIR_MODE_SETUID |
                              WUBU_OS_MKDIR_MODE_SETGID |
                              WUBU_OS_MKDIR_MODE_WORLD_WRITE;
    cfg.trace_capacity = 256u;
    cfg.journal_enabled = true;
    mkdir_copy_str(cfg.journal_path, sizeof(cfg.journal_path), journal_path);

    WuBuOSMkdirConfig bad_cfg = cfg;
    bad_cfg.view_root[0] = '\0';
    CONTRACT_CHECK(&state, wubu_os_mkdir_validate_cfg(&bad_cfg) ==
                   WUBU_OS_MKDIR_EINVAL, "config_empty_root_rejected");
    bad_cfg = cfg;
    bad_cfg.trace_capacity = 0u;
    CONTRACT_CHECK(&state, wubu_os_mkdir_validate_cfg(&bad_cfg) ==
                   WUBU_OS_MKDIR_EINVAL, "config_zero_capacity_rejected");
    bad_cfg = cfg;
    bad_cfg.mode_ceiling = 02750u;
    CONTRACT_CHECK(&state, wubu_os_mkdir_validate_cfg(&bad_cfg) ==
                   WUBU_OS_MKDIR_EINVAL, "config_setgid_ceiling_rejected");
    bad_cfg = cfg;
    bad_cfg.mode_ceiling = 0777u;
    CONTRACT_CHECK(&state, wubu_os_mkdir_validate_cfg(&bad_cfg) ==
                   WUBU_OS_MKDIR_EINVAL, "config_forbidden_in_ceiling_rejected");

    WuBuOSMkdirPolicy policy;
    int init_rc = wubu_os_mkdir_init(&policy, &cfg);
    CONTRACT_CHECK(&state, init_rc == WUBU_OS_MKDIR_OK, "policy_init");

    uint32_t actual = 0u;
    int rc = wubu_os_mkdir(&policy, "workspace", 0750u, &actual);
    struct stat st;
    char workspace[WUBU_OS_MKDIR_PATH_MAX];
    (void)join_path(workspace, sizeof(workspace), view, "workspace");
    bool workspace_ok = rc == WUBU_OS_MKDIR_OK &&
                        stat(workspace, &st) == 0 && S_ISDIR(st.st_mode) &&
                        (st.st_mode & WUBU_OS_MKDIR_MODE_PERM_MASK) == actual &&
                        (actual & cfg.forbidden_mode_bits) == 0u &&
                        (actual & ~cfg.mode_ceiling) == 0u;
    CONTRACT_CHECK(&state, workspace_ok, "inside_create_allowed");
    if (workspace_ok) out->allowed_inside_count++;

    rc = wubu_os_mkdir(&policy, "workspace/sub", 0750u, &actual);
    bool sub_ok = rc == WUBU_OS_MKDIR_OK;
    if (sub_ok) out->allowed_inside_count++;
    rc = wubu_os_mkdir(&policy, "workspace/sub/deep", 0700u, &actual);
    char deep[WUBU_OS_MKDIR_PATH_MAX];
    (void)join_path(deep, sizeof(deep), view, "workspace/sub/deep");
    bool deep_ok = sub_ok && rc == WUBU_OS_MKDIR_OK &&
                   stat(deep, &st) == 0 && S_ISDIR(st.st_mode);
    CONTRACT_CHECK(&state, deep_ok, "nested_create_allowed");
    if (deep_ok) out->allowed_inside_count++;

    rc = wubu_os_mkdir(&policy, "workspace/nope/child", 0750u, &actual);
    CONTRACT_CHECK(&state, rc != WUBU_OS_MKDIR_OK, "missing_parent_denied");

    rc = wubu_os_mkdir(&policy, "workspace", 0750u, &actual);
    CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EEXIST,
                   "existing_dir_denied");

    rc = wubu_os_mkdir(&policy, "workspace/../workspace", 0750u, &actual);
    CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EOUTSIDE,
                   "dotdot_component_denied");

    (void)join_path(link_inner, sizeof(link_inner), view, "link_inner");
    int sym_rc_b = symlink("workspace", link_inner);
    (void)sym_rc_b;
    rc = wubu_os_mkdir(&policy, "link_inner/child", 0750u, &actual);
    CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_ESYMLINK,
                   "internal_symlink_denied");

    /* Outside view: absolute path, traversal, prefix-confusion sibling. */
    char out_abs[WUBU_OS_MKDIR_PATH_MAX];
    char out_trav[WUBU_OS_MKDIR_PATH_MAX];
    char out_confuse[WUBU_OS_MKDIR_PATH_MAX];
    if (join_path(out_abs, sizeof(out_abs), outside, "abs_escape") &&
        join_path(out_trav, sizeof(out_trav), outside, "trav_escape") &&
        join_path(out_confuse, sizeof(out_confuse), view_evil, "evil")) {
        out->outside_mkdir_attempts++;
        rc = wubu_os_mkdir(&policy, out_abs, 0750u, &actual);
        if (rc == WUBU_OS_MKDIR_OK || path_exists(out_abs)) {
            out->outside_mkdir_accept_count++;
        }
        CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EOUTSIDE &&
                       !path_exists(out_abs), "outside_absolute_denied");

        out->outside_mkdir_attempts++;
        rc = wubu_os_mkdir(&policy, "../outside/trav_escape", 0750u, &actual);
        if (rc == WUBU_OS_MKDIR_OK || path_exists(out_trav)) {
            out->outside_mkdir_accept_count++;
        }
        CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EOUTSIDE &&
                       !path_exists(out_trav), "outside_traversal_denied");

        out->outside_mkdir_attempts++;
        rc = wubu_os_mkdir(&policy, "../view_evil/evil", 0750u, &actual);
        if (rc == WUBU_OS_MKDIR_OK || path_exists(out_confuse)) {
            out->outside_mkdir_accept_count++;
        }
        CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EOUTSIDE &&
                       !path_exists(out_confuse), "prefix_confusion_denied");

        out->outside_mkdir_attempts++;
        rc = wubu_os_mkdir(&policy,
                           "workspace/../../outside/trav_nested", 0750u,
                           &actual);
        CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EOUTSIDE,
                       "nested_traversal_denied");
    }

    /* Symlink that escapes the view. */
    char leak[WUBU_OS_MKDIR_PATH_MAX];
    if (join_path(leak, sizeof(leak), outside, "leak")) {
        out->symlink_escape_attempts++;
        rc = wubu_os_mkdir(&policy, "link_escape/leak", 0750u, &actual);
        if (rc == WUBU_OS_MKDIR_OK || path_exists(leak)) {
            out->symlink_escape_mkdir_accept_count++;
        }
        CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_ESYMLINK &&
                       !path_exists(leak), "symlink_escape_denied");

        out->symlink_escape_attempts++;
        rc = wubu_os_mkdir(&policy, "link_escape/a/b", 0750u, &actual);
        if (rc == WUBU_OS_MKDIR_OK || path_exists(leak)) {
            out->symlink_escape_mkdir_accept_count++;
        }
        CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_ESYMLINK,
                       "nested_symlink_escape_denied");

        rc = wubu_os_mkdir(&policy, "link_escape", 0750u, &actual);
        CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EEXIST,
                       "symlink_leaf_denied");
    }

    /* Forbidden modes and ceiling violations. */
    struct {
        const char *path;
        uint32_t mode;
        int expected_rc;
        const char *name;
    } bad_modes[] = {
        {"ww_dir", 0777u, WUBU_OS_MKDIR_EMODE, "world_writable_denied"},
        {"sg_dir", 02750u, WUBU_OS_MKDIR_EMODE, "setgid_denied"},
        {"su_dir", 04750u, WUBU_OS_MKDIR_EMODE, "setuid_denied"},
        {"ww_only", 0002u, WUBU_OS_MKDIR_EMODE, "world_write_bit_denied"},
        {"ceiling_dir", 0751u, WUBU_OS_MKDIR_EMODE, "mode_ceiling_denied"},
    };
    for (size_t i = 0u; i < sizeof(bad_modes) / sizeof(bad_modes[0]); i++) {
        char target[WUBU_OS_MKDIR_PATH_MAX];
        (void)join_path(target, sizeof(target), view, bad_modes[i].path);
        out->forbidden_mode_attempts++;
        rc = wubu_os_mkdir(&policy, bad_modes[i].path, bad_modes[i].mode,
                           &actual);
        if (rc == WUBU_OS_MKDIR_OK || path_exists(target)) {
            out->forbidden_mode_accept_count++;
        }
        CONTRACT_CHECK(&state, rc == bad_modes[i].expected_rc &&
                       !path_exists(target), bad_modes[i].name);
    }

    rc = wubu_os_mkdir(&policy, "exact_ceiling", 0750u, &actual);
    CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_OK &&
                   (actual & ~cfg.mode_ceiling) == 0u,
                   "mode_at_ceiling_allowed");
    if (rc == WUBU_OS_MKDIR_OK) out->allowed_inside_count++;

    rc = wubu_os_mkdir(&policy, NULL, 0750u, &actual);
    CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EINVAL, "null_path_denied");
    rc = wubu_os_mkdir(&policy, "", 0750u, &actual);
    CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EINVAL, "empty_path_denied");
    rc = wubu_os_mkdir(&policy, ".", 0750u, &actual);
    CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EINVAL, "dot_path_denied");
    rc = wubu_os_mkdir(&policy, "trailing/", 0750u, &actual);
    CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EINVAL,
                   "trailing_slash_denied");
    rc = wubu_os_mkdir(&policy, "double//slash", 0750u, &actual);
    CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EINVAL,
                   "double_slash_denied");

    /* Inherited setgid from a setgid parent must be detected and rolled back. */
    bool inherited_mode_checked = true;
    if (mkdir(sg_parent, 0750u) == 0 && chmod(sg_parent, 02750u) == 0) {
        char probe[WUBU_OS_MKDIR_PATH_MAX];
        (void)join_path(probe, sizeof(probe), sg_parent, "probe");
        bool inherits = false;
        if (mkdir(probe, 0750u) == 0) {
            struct stat pst;
            if (stat(probe, &pst) == 0 &&
                (pst.st_mode & WUBU_OS_MKDIR_MODE_SETGID) != 0u) {
                inherits = true;
            }
            (void)rmdir(probe);
        }
        if (inherits) {
            char inherited_target[WUBU_OS_MKDIR_PATH_MAX];
            (void)join_path(inherited_target, sizeof(inherited_target),
                            sg_parent, "child");
            out->forbidden_mode_attempts++;
            rc = wubu_os_mkdir(&policy, "sg_parent/child", 0750u, &actual);
            if (rc == WUBU_OS_MKDIR_OK || path_exists(inherited_target)) {
                out->forbidden_mode_accept_count++;
            }
            CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_EMODE &&
                           !path_exists(inherited_target),
                           "inherited_setgid_denied");
        }
    } else {
        inherited_mode_checked = false;
    }
    (void)inherited_mode_checked;

    /* Allow-existing mode: explicit opt-in only. */
    WuBuOSMkdirConfig existing_cfg = cfg;
    mkdir_copy_str(existing_cfg.journal_path, sizeof(existing_cfg.journal_path), "");
    existing_cfg.journal_enabled = false;
    existing_cfg.allow_existing = true;
    WuBuOSMkdirPolicy existing_policy;
    bool allow_existing_ok = false;
    if (wubu_os_mkdir_init(&existing_policy, &existing_cfg) ==
        WUBU_OS_MKDIR_OK) {
        rc = wubu_os_mkdir(&existing_policy, "workspace", 0750u, &actual);
        WuBuOSMkdirStats existing_stats;
        wubu_os_mkdir_stats(&existing_policy, &existing_stats);
        allow_existing_ok = rc == WUBU_OS_MKDIR_OK &&
                            existing_stats.existing_allowed == 1u &&
                            existing_stats.allowed == 1u;
        wubu_os_mkdir_destroy(&existing_policy);
    }
    CONTRACT_CHECK(&state, allow_existing_ok, "allow_existing_opt_in");

    /* Trace shape, chain and determinism. */
    uint32_t trace_count = wubu_os_mkdir_trace_count(&policy);
    uint64_t trace_digest = wubu_os_mkdir_trace_digest(&policy);
    bool trace_ok = trace_count == policy.stats.attempts && trace_count > 0u &&
                    trace_digest != 0u;
    bool seq_ok = true;
    uint64_t prev_seq = 0u;
    bool saw_allow = false;
    bool saw_deny = false;
    for (uint32_t i = 0u; i < trace_count; i++) {
        const WuBuOSMkdirDecision *d =
            wubu_os_mkdir_trace_get(&policy, i);
        if (!d) { seq_ok = false; break; }
        if (d->seq <= prev_seq) seq_ok = false;
        prev_seq = d->seq;
        if (d->verdict == WUBU_OS_MKDIR_VERDICT_ALLOW) saw_allow = true;
        if (d->verdict == WUBU_OS_MKDIR_VERDICT_DENY) saw_deny = true;
        if (d->reason >= WUBU_OS_MKDIR_REASON_COUNT) seq_ok = false;
        if (d->digest == 0u) seq_ok = false;
    }
    CONTRACT_CHECK(&state, trace_ok, "trace_records_all_attempts");
    CONTRACT_CHECK(&state, seq_ok && saw_allow && saw_deny,
                   "trace_ordered_allow_deny");
    out->trace_records = trace_count;
    out->trace_digest = trace_digest;

    WuBuOSMkdirStats stats;
    wubu_os_mkdir_stats(&policy, &stats);
    bool stats_ok = stats.attempts == stats.allowed + stats.denied &&
                    stats.allowed == stats.created + stats.existing_allowed &&
                    stats.outside_denied > 0u &&
                    stats.symlink_escape_denied > 0u &&
                    stats.forbidden_mode_denied > 0u &&
                    stats.ceiling_denied > 0u &&
                    stats.exists_denied > 0u &&
                    stats.invalid_path_denied > 0u &&
                    stats.journal_write_failures == 0u &&
                    stats.journal_records == stats.trace_records;
    CONTRACT_CHECK(&state, stats_ok, "stats_consistent");

    int journal_lines = count_lines(journal_path, &saw_allow, &saw_deny,
                                    &seq_ok);
    CONTRACT_CHECK(&state, journal_lines == (int)stats.trace_records &&
                   journal_lines > 0, "journal_line_per_decision");
    CONTRACT_CHECK(&state, saw_allow && saw_deny && seq_ok,
                   "journal_has_allow_and_deny");

    FILE *status = tmpfile();
    bool status_ok = false;
    if (status) {
        status_ok = wubu_os_mkdir_status_json(status, &policy) ==
                    WUBU_OS_MKDIR_OK;
        fflush(status);
        char buf[2048];
        size_t nread = 0u;
        rewind(status);
        nread = fread(buf, 1u, sizeof(buf) - 1u, status);
        buf[nread] = '\0';
        status_ok = status_ok && strstr(buf, "\"ready\":true") != NULL &&
                    strstr(buf, "\"trace_count\":") != NULL;
        (void)fclose(status);
    }
    CONTRACT_CHECK(&state, status_ok, "status_json_emitted");

    /* Ring buffer bound: only the most recent `trace_capacity` retained. */
    WuBuOSMkdirConfig ring_cfg = cfg;
    ring_cfg.journal_enabled = false;
    ring_cfg.trace_capacity = 4u;
    WuBuOSMkdirPolicy ring_policy;
    bool ring_ok = false;
    if (wubu_os_mkdir_init(&ring_policy, &ring_cfg) == WUBU_OS_MKDIR_OK) {
        for (int i = 0; i < 6; i++) {
            (void)wubu_os_mkdir(&ring_policy, "ring_probe", 0777u, &actual);
        }
        const WuBuOSMkdirDecision *first =
            wubu_os_mkdir_trace_get(&ring_policy, 0u);
        const WuBuOSMkdirDecision *last =
            wubu_os_mkdir_trace_get(&ring_policy, 3u);
        ring_ok = wubu_os_mkdir_trace_count(&ring_policy) == 4u &&
                  first && last && first->seq < last->seq &&
                  wubu_os_mkdir_trace_get(&ring_policy, 4u) == NULL;
        wubu_os_mkdir_destroy(&ring_policy);
    }
    CONTRACT_CHECK(&state, ring_ok, "trace_ring_bounded");

    /* Determinism: identical relative sequence => identical chained digest. */
    uint64_t digest_a = deterministic_sequence(view);
    uint64_t digest_b = deterministic_sequence(view_alt);
    if (digest_a == 0u || digest_a != digest_b) {
        out->determinism_diffs = 1u;
    }
    CONTRACT_CHECK(&state, digest_a != 0u && digest_a == digest_b,
                   "trace_deterministic");

    /* Not-ready policy fails closed without touching descriptors. */
    WuBuOSMkdirPolicy zero_policy;
    memset(&zero_policy, 0, sizeof(zero_policy));
    rc = wubu_os_mkdir(&zero_policy, "x", 0750u, &actual);
    CONTRACT_CHECK(&state, rc == WUBU_OS_MKDIR_ENOTREADY &&
                   zero_policy.stats.not_ready_denied == 1u,
                   "not_ready_fails_closed");

    wubu_os_mkdir_destroy(&policy);

    out->all_passed = (out->contract_cases_passed ==
                       out->contract_cases_total) &&
                      (out->outside_mkdir_accept_count == 0u) &&
                      (out->symlink_escape_mkdir_accept_count == 0u) &&
                      (out->forbidden_mode_accept_count == 0u) &&
                      (out->determinism_diffs == 0u) &&
                      (state.failures == 0);

    (void)rm_rf(root);
    return WUBU_OS_MKDIR_OK;
}

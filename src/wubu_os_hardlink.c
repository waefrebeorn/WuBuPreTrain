/*
 * wubu_os_hardlink.c -- Harness-mediated hard-link creation policy for WuBuOS.
 *
 * The policy consumes already-canonical allowed view roots supplied by the
 * harness (the rooted restricted file view is implemented elsewhere), rejects
 * every target that is not a regular file inside the caller's view, rejects
 * destination escapes, and rejects inodes attributed to another task.  Allowed
 * links are performed through link(2) and the target inode is attributed to
 * the requesting task.  Every request produces a deterministic chained
 * decision record suitable as a wizard-training trace.
 */

#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#include "wubu_os_hardlink.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* ==========================================================================
 * Small deterministic helpers
 * ========================================================================== */

static uint64_t hl_fnv1a_update(uint64_t hash, const void *data, size_t len)
{
    const unsigned char *bytes = (const unsigned char *)data;
    for (size_t i = 0u; i < len; i++) {
        hash ^= (uint64_t)bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static bool hl_text_ok(const char *s, size_t max_len)
{
    if (!s || s[0] == '\0') return false;
    size_t len = strnlen(s, max_len);
    return len > 0u && len < max_len;
}

static bool hl_path_within(const char *root, const char *path)
{
    if (!root || !path || root[0] != '/' || path[0] != '/') return false;
    size_t rlen = strlen(root);
    while (rlen > 1u && root[rlen - 1u] == '/') rlen--;
    if (strncmp(root, path, rlen) != 0) return false;
    return path[rlen] == '\0' || path[rlen] == '/';
}

static const char *hl_basename(const char *path)
{
    if (!path) return "";
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static bool hl_build_path(const char *root, const char *path, char *out,
                          size_t cap)
{
    int n;
    if (path[0] == '/') {
        n = snprintf(out, cap, "%s", path);
    } else {
        n = snprintf(out, cap, "%s/%s", root, path);
    }
    return n > 0 && (size_t)n < cap;
}

static bool hl_split_path(const char *path, char *parent, size_t parent_cap,
                          char *base, size_t base_cap)
{
    const char *slash = strrchr(path, '/');
    if (!slash || slash == path || slash[1] == '\0') return false;
    size_t parent_len = (size_t)(slash - path);
    if (parent_len >= parent_cap) return false;
    memcpy(parent, path, parent_len);
    parent[parent_len] = '\0';
    const char *name = slash + 1;
    size_t name_len = strlen(name);
    if (name_len == 0u || name_len >= base_cap) return false;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return false;
    memcpy(base, name, name_len + 1u);
    return true;
}

static bool hl_canonical_existing(const char *path, char *out, size_t cap)
{
    char resolved[PATH_MAX];
    if (realpath(path, resolved) == NULL) return false;
    size_t len = strlen(resolved);
    if (len >= cap) return false;
    memcpy(out, resolved, len + 1u);
    return true;
}

static uint64_t hl_decision_hash(uint64_t prev, const WuBuOSHardlinkDecision *d)
{
    char buf[512];
    int n = snprintf(buf, sizeof(buf),
                     "seq=%llu|task=%s|verdict=%u|reason=%u|rc=%d|"
                     "target=%s|link=%s",
                     (unsigned long long)d->seq, d->task_id,
                     (unsigned)d->verdict, (unsigned)d->reason, d->rc,
                     hl_basename(d->target), hl_basename(d->link));
    if (n < 0) return prev;
    size_t used = (size_t)n < sizeof(buf) ? (size_t)n : sizeof(buf) - 1u;
    return hl_fnv1a_update(prev, buf, used);
}

/* ==========================================================================
 * Configuration and lifecycle
 * ========================================================================== */

void wubu_os_hardlink_default_cfg(WuBuOSHardlinkCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_views = 16u;
    cfg->max_inodes = 256u;
    cfg->trace_capacity = 128u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->journal_path[0] = '\0';
}

int wubu_os_hardlink_validate_cfg(const WuBuOSHardlinkCfg *cfg)
{
    if (!cfg) return WUBU_OS_HARDLINK_EINVAL;
    if (cfg->max_views == 0u || cfg->max_inodes == 0u ||
        cfg->trace_capacity == 0u) {
        return WUBU_OS_HARDLINK_EINVAL;
    }
    if (cfg->journal_enabled) {
        if (!hl_text_ok(cfg->journal_path, sizeof(cfg->journal_path))) {
            return WUBU_OS_HARDLINK_EINVAL;
        }
    }
    return WUBU_OS_HARDLINK_OK;
}

int wubu_os_hardlink_init(WuBuOSHardlinkEngine *engine,
                          const WuBuOSHardlinkCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_HARDLINK_EINVAL;
    int vrc = wubu_os_hardlink_validate_cfg(cfg);
    if (vrc != WUBU_OS_HARDLINK_OK) return vrc;

    memset(engine, 0, sizeof(*engine));
    engine->cfg = *cfg;
    engine->journal_fd = -1;
    engine->trace_cap = cfg->trace_capacity;

    engine->views = (WuBuOSHardlinkRegisteredView *)calloc(
        cfg->max_views, sizeof(*engine->views));
    engine->inodes = (WuBuOSHardlinkInodeOwner *)calloc(
        cfg->max_inodes, sizeof(*engine->inodes));
    engine->trace = (WuBuOSHardlinkDecision *)calloc(
        cfg->trace_capacity, sizeof(*engine->trace));
    if (!engine->views || !engine->inodes || !engine->trace) {
        wubu_os_hardlink_destroy(engine);
        return WUBU_OS_HARDLINK_ENOMEM;
    }

    if (cfg->journal_enabled) {
        engine->journal_fd = open(cfg->journal_path,
                                  O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC,
                                  0644);
        if (engine->journal_fd < 0) {
            wubu_os_hardlink_destroy(engine);
            return WUBU_OS_HARDLINK_EJOURNAL;
        }
    }

    engine->ready = true;
    return WUBU_OS_HARDLINK_OK;
}

void wubu_os_hardlink_destroy(WuBuOSHardlinkEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        (void)close(engine->journal_fd);
        engine->journal_fd = -1;
    }
    free(engine->views);
    free(engine->inodes);
    free(engine->trace);
    engine->views = NULL;
    engine->inodes = NULL;
    engine->trace = NULL;
    engine->view_count = 0u;
    engine->inode_count = 0u;
    engine->trace_count = 0u;
    engine->trace_head = 0u;
    engine->ready = false;
}

/* ==========================================================================
 * View registry and inode attribution
 * ========================================================================== */

static const WuBuOSHardlinkRegisteredView *
hl_find_view(const WuBuOSHardlinkEngine *engine, const char *task_id)
{
    for (uint32_t i = 0u; i < engine->view_count; i++) {
        if (strcmp(engine->views[i].task_id, task_id) == 0) {
            return &engine->views[i];
        }
    }
    return NULL;
}

static bool hl_other_view_contains(const WuBuOSHardlinkEngine *engine,
                                   const char *caller_task, const char *path)
{
    for (uint32_t i = 0u; i < engine->view_count; i++) {
        const WuBuOSHardlinkRegisteredView *v = &engine->views[i];
        if (strcmp(v->task_id, caller_task) == 0) continue;
        if (hl_path_within(v->root, path)) return true;
    }
    return false;
}

int wubu_os_hardlink_register_view(WuBuOSHardlinkEngine *engine,
                                   const WuBuOSHardlinkView *view)
{
    if (!engine || !engine->ready || !view) return WUBU_OS_HARDLINK_EINVAL;
    if (!hl_text_ok(view->task_id, sizeof(view->task_id)) ||
        !hl_text_ok(view->root, sizeof(view->root))) {
        return WUBU_OS_HARDLINK_EINVAL;
    }
    if (hl_find_view(engine, view->task_id) != NULL) {
        return WUBU_OS_HARDLINK_EDUP;
    }
    if (engine->view_count >= engine->cfg.max_views) {
        return WUBU_OS_HARDLINK_EBOUND;
    }

    char resolved[WUBU_OS_HARDLINK_PATH_MAX];
    if (!hl_canonical_existing(view->root, resolved, sizeof(resolved))) {
        return WUBU_OS_HARDLINK_EINVAL;
    }
    struct stat st;
    if (stat(resolved, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return WUBU_OS_HARDLINK_EINVAL;
    }

    for (uint32_t i = 0u; i < engine->view_count; i++) {
        const char *other = engine->views[i].root;
        if (hl_path_within(other, resolved) || hl_path_within(resolved, other)) {
            return WUBU_OS_HARDLINK_EOVERLAP;
        }
    }

    WuBuOSHardlinkRegisteredView *slot = &engine->views[engine->view_count++];
    snprintf(slot->task_id, sizeof(slot->task_id), "%s", view->task_id);
    snprintf(slot->root, sizeof(slot->root), "%s", resolved);
    return WUBU_OS_HARDLINK_OK;
}

static const WuBuOSHardlinkInodeOwner *
hl_find_owner(const WuBuOSHardlinkEngine *engine, uint64_t dev, uint64_t ino)
{
    for (uint32_t i = 0u; i < engine->inode_count; i++) {
        if (engine->inodes[i].dev == dev && engine->inodes[i].ino == ino) {
            return &engine->inodes[i];
        }
    }
    return NULL;
}

static int hl_attribute_inode(WuBuOSHardlinkEngine *engine, uint64_t dev,
                              uint64_t ino, const char *task_id)
{
    const WuBuOSHardlinkInodeOwner *existing = hl_find_owner(engine, dev, ino);
    if (existing) {
        return strcmp(existing->task_id, task_id) == 0
                   ? WUBU_OS_HARDLINK_OK
                   : WUBU_OS_HARDLINK_ECROSSTASK;
    }
    if (engine->inode_count >= engine->cfg.max_inodes) {
        return WUBU_OS_HARDLINK_EBOUND;
    }
    WuBuOSHardlinkInodeOwner *slot = &engine->inodes[engine->inode_count++];
    slot->dev = dev;
    slot->ino = ino;
    snprintf(slot->task_id, sizeof(slot->task_id), "%s", task_id);
    engine->stats.inodes_tracked = engine->inode_count;
    return WUBU_OS_HARDLINK_OK;
}

/* ==========================================================================
 * Decision trace and optional NDJSON journal
 * ========================================================================== */

static void hl_trace_push(WuBuOSHardlinkEngine *engine,
                          const WuBuOSHardlinkDecision *decision)
{
    if (engine->trace_cap > 0u && engine->trace) {
        if (engine->trace_count < engine->trace_cap) {
            uint32_t pos = (engine->trace_head + engine->trace_count) %
                           engine->trace_cap;
            engine->trace[pos] = *decision;
            engine->trace_count++;
        } else {
            engine->trace[engine->trace_head] = *decision;
            engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
        }
    }
    engine->chain_digest = decision->chain_digest;
    engine->stats.chain_digest = engine->chain_digest;
}

static int hl_write_all(int fd, const char *data, size_t len)
{
    size_t written = 0u;
    while (written < len) {
        ssize_t n = write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_HARDLINK_EIO;
        }
        written += (size_t)n;
    }
    return WUBU_OS_HARDLINK_OK;
}

static void hl_escape_json(const char *in, char *out, size_t cap)
{
    if (!out || cap == 0u) return;
    size_t w = 0u;
    for (size_t i = 0u; in && in[i] != '\0' && w + 1u < cap; i++) {
        unsigned char c = (unsigned char)in[i];
        if (c == '"' || c == '\\') {
            if (w + 2u >= cap) break;
            out[w++] = '\\';
            out[w++] = (char)c;
        } else if (c < 0x20u) {
            out[w++] = ' ';
        } else {
            out[w++] = (char)c;
        }
    }
    out[w] = '\0';
}

static int hl_journal_write(WuBuOSHardlinkEngine *engine,
                            const WuBuOSHardlinkDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) {
        return WUBU_OS_HARDLINK_OK;
    }
    char task[WUBU_OS_HARDLINK_ID_MAX * 2u];
    char target[WUBU_OS_HARDLINK_PATH_MAX * 2u];
    char link[WUBU_OS_HARDLINK_PATH_MAX * 2u];
    hl_escape_json(d->task_id, task, sizeof(task));
    hl_escape_json(d->target, target, sizeof(target));
    hl_escape_json(d->link, link, sizeof(link));

    const char *verdict = d->verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW
                              ? "allow" : "deny";
    char line[2u * WUBU_OS_HARDLINK_PATH_MAX * 2u + 512u];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"task\":\"%s\",\"target\":\"%s\","
                     "\"link\":\"%s\",\"verdict\":\"%s\",\"reason\":\"%s\","
                     "\"rc\":%d,\"dev\":%llu,\"ino\":%llu,\"mode\":%llu,"
                     "\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq, task, target, link, verdict,
                     wubu_os_hardlink_reason_name(d->reason), d->rc,
                     (unsigned long long)d->target_dev,
                     (unsigned long long)d->target_ino,
                     (unsigned long long)d->target_mode,
                     (unsigned long long)d->chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_HARDLINK_EJOURNAL;
    }
    int rc = hl_write_all(engine->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_HARDLINK_OK && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) rc = WUBU_OS_HARDLINK_EJOURNAL;
    }
    if (rc != WUBU_OS_HARDLINK_OK) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_HARDLINK_EJOURNAL;
    }
    return WUBU_OS_HARDLINK_OK;
}

static int hl_finish(WuBuOSHardlinkEngine *engine, WuBuOSHardlinkDecision *d,
                     int rc, uint8_t reason, WuBuOSHardlinkDecision *out)
{
    d->rc = rc;
    d->reason = reason;
    d->verdict = (rc == WUBU_OS_HARDLINK_OK)
                     ? WUBU_OS_HARDLINK_VERDICT_ALLOW
                     : WUBU_OS_HARDLINK_VERDICT_DENY;
    d->chain_digest = hl_decision_hash(engine->chain_digest, d);

    engine->stats.requests++;
    if (d->verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW) {
        engine->stats.allowed++;
    } else {
        engine->stats.denied++;
    }
    switch ((WuBuOSHardlinkReason)reason) {
    case WUBU_OS_HARDLINK_REASON_OUTSIDE_VIEW:
        engine->stats.outside_attempts++;
        if (d->verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW) {
            engine->stats.outside_accepted++;
        }
        break;
    case WUBU_OS_HARDLINK_REASON_LINK_OUTSIDE_VIEW:
        engine->stats.outside_link_attempts++;
        if (d->verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW) {
            engine->stats.outside_link_accepted++;
        }
        break;
    case WUBU_OS_HARDLINK_REASON_NOT_REGULAR:
        if (S_ISDIR((mode_t)d->target_mode)) {
            engine->stats.directory_attempts++;
            if (d->verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW) {
                engine->stats.directory_accepted++;
            }
        } else if (S_ISLNK((mode_t)d->target_mode)) {
            engine->stats.symlink_attempts++;
            if (d->verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW) {
                engine->stats.symlink_accepted++;
            }
        }
        break;
    case WUBU_OS_HARDLINK_REASON_CROSS_TASK:
        engine->stats.cross_task_attempts++;
        if (d->verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW) {
            engine->stats.cross_task_accepted++;
        }
        break;
    case WUBU_OS_HARDLINK_REASON_LINK_EXISTS:
    case WUBU_OS_HARDLINK_REASON_SAME_INODE:
        engine->stats.link_exists_denied++;
        break;
    case WUBU_OS_HARDLINK_REASON_INVALID:
    case WUBU_OS_HARDLINK_REASON_VIEW_UNKNOWN:
        engine->stats.invalid_requests++;
        break;
    default:
        break;
    }

    hl_trace_push(engine, d);
    engine->stats.journal_records++;
    int jrc = hl_journal_write(engine, d);
    if (out) *out = *d;
    return jrc == WUBU_OS_HARDLINK_OK ? rc : jrc;
}

/* ==========================================================================
 * Policy evaluation and mediated link creation
 * ========================================================================== */

static int hl_check_regular_and_owner(WuBuOSHardlinkEngine *engine,
                                      const char *task_id,
                                      const char *target_real,
                                      struct stat *st_out, uint8_t *reason_out)
{
    struct stat st;
    if (lstat(target_real, &st) != 0) {
        *reason_out = WUBU_OS_HARDLINK_REASON_TARGET_MISSING;
        return WUBU_OS_HARDLINK_EIO;
    }
    if (!S_ISREG(st.st_mode)) {
        *reason_out = WUBU_OS_HARDLINK_REASON_NOT_REGULAR;
        if (st_out) *st_out = st;
        return WUBU_OS_HARDLINK_ENOTREG;
    }
    const WuBuOSHardlinkInodeOwner *owner = hl_find_owner(
        engine, (uint64_t)st.st_dev, (uint64_t)st.st_ino);
    if (owner && strcmp(owner->task_id, task_id) != 0) {
        *reason_out = WUBU_OS_HARDLINK_REASON_CROSS_TASK;
        if (st_out) *st_out = st;
        return WUBU_OS_HARDLINK_ECROSSTASK;
    }
    if (st_out) *st_out = st;
    return WUBU_OS_HARDLINK_OK;
}

int wubu_os_hardlink_create(WuBuOSHardlinkEngine *engine, const char *task_id,
                            const char *target_path, const char *link_path,
                            WuBuOSHardlinkDecision *out)
{
    if (!engine || !engine->ready) {
        return WUBU_OS_HARDLINK_EINVAL;
    }

    WuBuOSHardlinkDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = engine->seq++;
    if (task_id) snprintf(d.task_id, sizeof(d.task_id), "%s", task_id);
    if (target_path) snprintf(d.target, sizeof(d.target), "%s", target_path);
    if (link_path) snprintf(d.link, sizeof(d.link), "%s", link_path);

    if (!hl_text_ok(task_id, sizeof(d.task_id)) ||
        !hl_text_ok(target_path, WUBU_OS_HARDLINK_PATH_MAX) ||
        !hl_text_ok(link_path, WUBU_OS_HARDLINK_PATH_MAX)) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EINVAL,
                         WUBU_OS_HARDLINK_REASON_INVALID, out);
    }

    const WuBuOSHardlinkRegisteredView *view = hl_find_view(engine, task_id);
    if (!view) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_ENOVIEW,
                         WUBU_OS_HARDLINK_REASON_VIEW_UNKNOWN, out);
    }

    char joined_target[WUBU_OS_HARDLINK_PATH_MAX * 2u];
    if (!hl_build_path(view->root, target_path, joined_target,
                       sizeof(joined_target))) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EINVAL,
                         WUBU_OS_HARDLINK_REASON_INVALID, out);
    }

    char target_parent[WUBU_OS_HARDLINK_PATH_MAX * 2u];
    char target_base[WUBU_OS_HARDLINK_PATH_MAX];
    if (!hl_split_path(joined_target, target_parent, sizeof(target_parent),
                       target_base, sizeof(target_base))) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EINVAL,
                         WUBU_OS_HARDLINK_REASON_INVALID, out);
    }
    char target_parent_real[PATH_MAX];
    if (realpath(target_parent, target_parent_real) == NULL) {
        uint8_t reason = hl_path_within(view->root, joined_target)
                             ? WUBU_OS_HARDLINK_REASON_TARGET_MISSING
                             : WUBU_OS_HARDLINK_REASON_OUTSIDE_VIEW;
        int rc = (reason == WUBU_OS_HARDLINK_REASON_OUTSIDE_VIEW)
                     ? WUBU_OS_HARDLINK_EOUTSIDE
                     : WUBU_OS_HARDLINK_EIO;
        return hl_finish(engine, &d, rc, reason, out);
    }
    char target_real[WUBU_OS_HARDLINK_PATH_MAX];
    int tn = snprintf(target_real, sizeof(target_real), "%s/%s",
                      target_parent_real, target_base);
    if (tn < 0 || (size_t)tn >= sizeof(target_real)) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EINVAL,
                         WUBU_OS_HARDLINK_REASON_INVALID, out);
    }
    snprintf(d.target, sizeof(d.target), "%s", target_real);

    if (hl_other_view_contains(engine, task_id, target_real)) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_ECROSSTASK,
                         WUBU_OS_HARDLINK_REASON_CROSS_TASK, out);
    }
    if (!hl_path_within(view->root, target_real)) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EOUTSIDE,
                         WUBU_OS_HARDLINK_REASON_OUTSIDE_VIEW, out);
    }

    char joined_link[WUBU_OS_HARDLINK_PATH_MAX * 2u];
    if (!hl_build_path(view->root, link_path, joined_link,
                       sizeof(joined_link))) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EINVAL,
                         WUBU_OS_HARDLINK_REASON_INVALID, out);
    }

    char link_parent[WUBU_OS_HARDLINK_PATH_MAX * 2u];
    char link_base[WUBU_OS_HARDLINK_PATH_MAX];
    if (!hl_split_path(joined_link, link_parent, sizeof(link_parent),
                       link_base, sizeof(link_base))) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EINVAL,
                         WUBU_OS_HARDLINK_REASON_INVALID, out);
    }
    char parent_real[PATH_MAX];
    if (realpath(link_parent, parent_real) == NULL) {
        uint8_t reason = hl_path_within(view->root, joined_link)
                             ? WUBU_OS_HARDLINK_REASON_LINK_PARENT_MISSING
                             : WUBU_OS_HARDLINK_REASON_LINK_OUTSIDE_VIEW;
        int rc = (reason == WUBU_OS_HARDLINK_REASON_LINK_OUTSIDE_VIEW)
                     ? WUBU_OS_HARDLINK_EOUTSIDE
                     : WUBU_OS_HARDLINK_EIO;
        return hl_finish(engine, &d, rc, reason, out);
    }

    char link_real[WUBU_OS_HARDLINK_PATH_MAX];
    int ln = snprintf(link_real, sizeof(link_real), "%s/%s", parent_real,
                      link_base);
    if (ln < 0 || (size_t)ln >= sizeof(link_real)) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EINVAL,
                         WUBU_OS_HARDLINK_REASON_INVALID, out);
    }
    snprintf(d.link, sizeof(d.link), "%s", link_real);

    if (hl_other_view_contains(engine, task_id, link_real)) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_ECROSSTASK,
                         WUBU_OS_HARDLINK_REASON_CROSS_TASK, out);
    }
    if (!hl_path_within(view->root, link_real)) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EOUTSIDE,
                         WUBU_OS_HARDLINK_REASON_LINK_OUTSIDE_VIEW, out);
    }

    struct stat target_st;
    memset(&target_st, 0, sizeof(target_st));
    uint8_t reason = WUBU_OS_HARDLINK_REASON_ALLOWED;
    int prc = hl_check_regular_and_owner(engine, task_id, target_real,
                                         &target_st, &reason);
    d.target_dev = (uint64_t)target_st.st_dev;
    d.target_ino = (uint64_t)target_st.st_ino;
    d.target_mode = (uint64_t)target_st.st_mode;
    if (prc != WUBU_OS_HARDLINK_OK) {
        return hl_finish(engine, &d, prc, reason, out);
    }

    struct stat link_st;
    if (lstat(link_real, &link_st) == 0) {
        if (link_st.st_dev == target_st.st_dev &&
            link_st.st_ino == target_st.st_ino) {
            return hl_finish(engine, &d, WUBU_OS_HARDLINK_EEXIST,
                             WUBU_OS_HARDLINK_REASON_SAME_INODE, out);
        }
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EEXIST,
                         WUBU_OS_HARDLINK_REASON_LINK_EXISTS, out);
    }

    if (hl_find_owner(engine, (uint64_t)target_st.st_dev,
                      (uint64_t)target_st.st_ino) == NULL &&
        engine->inode_count >= engine->cfg.max_inodes) {
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EBOUND,
                         WUBU_OS_HARDLINK_REASON_ALIAS_BOUND, out);
    }

    if (link(target_real, link_real) != 0) {
        int err = errno;
        if (err == EEXIST) {
            return hl_finish(engine, &d, WUBU_OS_HARDLINK_EEXIST,
                             WUBU_OS_HARDLINK_REASON_LINK_EXISTS, out);
        }
        return hl_finish(engine, &d, WUBU_OS_HARDLINK_EIO,
                         WUBU_OS_HARDLINK_REASON_SYSTEM_ERROR, out);
    }

    int arc = hl_attribute_inode(engine, (uint64_t)target_st.st_dev,
                                 (uint64_t)target_st.st_ino, task_id);
    if (arc != WUBU_OS_HARDLINK_OK) {
        (void)unlink(link_real);
        uint8_t areason = (arc == WUBU_OS_HARDLINK_ECROSSTASK)
                              ? WUBU_OS_HARDLINK_REASON_CROSS_TASK
                              : WUBU_OS_HARDLINK_REASON_ALIAS_BOUND;
        return hl_finish(engine, &d, arc, areason, out);
    }

    return hl_finish(engine, &d, WUBU_OS_HARDLINK_OK,
                     WUBU_OS_HARDLINK_REASON_ALLOWED, out);
}

/* ==========================================================================
 * Trace and telemetry accessors
 * ========================================================================== */

const WuBuOSHardlinkDecision *
wubu_os_hardlink_trace_get(const WuBuOSHardlinkEngine *engine, uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_hardlink_trace_count(const WuBuOSHardlinkEngine *engine)
{
    return engine ? engine->trace_count : 0u;
}

uint64_t wubu_os_hardlink_trace_digest(const WuBuOSHardlinkEngine *engine)
{
    return engine ? engine->chain_digest : 0u;
}

void wubu_os_hardlink_stats(const WuBuOSHardlinkEngine *engine,
                            WuBuOSHardlinkStats *out)
{
    if (!engine || !out) return;
    *out = engine->stats;
}

const char *wubu_os_hardlink_reason_name(uint8_t reason)
{
    switch ((WuBuOSHardlinkReason)reason) {
    case WUBU_OS_HARDLINK_REASON_ALLOWED: return "allowed";
    case WUBU_OS_HARDLINK_REASON_OUTSIDE_VIEW: return "outside_view";
    case WUBU_OS_HARDLINK_REASON_LINK_OUTSIDE_VIEW:
        return "link_outside_view";
    case WUBU_OS_HARDLINK_REASON_TARGET_MISSING: return "target_missing";
    case WUBU_OS_HARDLINK_REASON_NOT_REGULAR: return "not_regular";
    case WUBU_OS_HARDLINK_REASON_CROSS_TASK: return "cross_task";
    case WUBU_OS_HARDLINK_REASON_LINK_EXISTS: return "link_exists";
    case WUBU_OS_HARDLINK_REASON_SAME_INODE: return "same_inode";
    case WUBU_OS_HARDLINK_REASON_VIEW_UNKNOWN: return "view_unknown";
    case WUBU_OS_HARDLINK_REASON_INVALID: return "invalid";
    case WUBU_OS_HARDLINK_REASON_LINK_PARENT_MISSING:
        return "link_parent_missing";
    case WUBU_OS_HARDLINK_REASON_ALIAS_BOUND: return "alias_bound";
    case WUBU_OS_HARDLINK_REASON_SYSTEM_ERROR: return "system_error";
    default: return "unknown";
    }
}
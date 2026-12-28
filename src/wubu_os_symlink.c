/*
 * wubu_os_symlink.c -- Symlink creation and follow mediation for WuBuOS.
 *
 * Resolution is component-by-component and follows symlink chains explicitly
 * with a configured hop bound, so an alias that points outside the caller's
 * view is rejected before any directory entry is created or followed.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_symlink.h"

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define SYMLINK_FNV_OFFSET 1469598103934665603ull
#define SYMLINK_FNV_PRIME  1099511628211ull

static void copy_str(char *dst, size_t cap, const char *src)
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

static int copy_bounded(char *dst, size_t cap, const char *src)
{
    if (!dst || !src || cap == 0u) return WUBU_OS_SYMLINK_EINVAL;
    size_t len = strlen(src);
    if (len + 1u > cap) return WUBU_OS_SYMLINK_EBOUND;
    memcpy(dst, src, len + 1u);
    return WUBU_OS_SYMLINK_OK;
}

static int join_paths(const char *a, const char *b, char *out, size_t cap)
{
    if (!a || !b || !out || cap == 0u) return WUBU_OS_SYMLINK_EINVAL;
    size_t alen = strlen(a);
    size_t blen = strlen(b);
    if (alen == 0u) return WUBU_OS_SYMLINK_EINVAL;
    bool a_root = (alen == 1u && a[0] == '/');
    size_t need = alen + (a_root ? 0u : 1u) + blen;
    if (need + 1u > cap) return WUBU_OS_SYMLINK_EBOUND;
    memcpy(out, a, alen);
    size_t pos = alen;
    if (!a_root) out[pos++] = '/';
    memcpy(out + pos, b, blen);
    out[pos + blen] = '\0';
    return WUBU_OS_SYMLINK_OK;
}

static int canonicalize_dir(const char *dir, char *out, size_t cap)
{
    if (!dir || !out || cap == 0u) return WUBU_OS_SYMLINK_EINVAL;
    char resolved[PATH_MAX];
    if (!realpath(dir, resolved)) {
        if (errno == ENOENT || errno == ENOTDIR)
            return WUBU_OS_SYMLINK_ENOENT;
        return WUBU_OS_SYMLINK_EIO;
    }
    size_t len = strlen(resolved);
    if (len + 1u > cap) return WUBU_OS_SYMLINK_EBOUND;
    memcpy(out, resolved, len + 1u);
    return WUBU_OS_SYMLINK_OK;
}

static int split_parent(const char *path, char *parent, size_t pcap,
                        char *base, size_t bcap)
{
    if (!path || !parent || !base || pcap == 0u || bcap == 0u)
        return WUBU_OS_SYMLINK_EINVAL;
    size_t len = strlen(path);
    while (len > 1u && path[len - 1u] == '/') len--;
    if (len == 0u) return WUBU_OS_SYMLINK_EINVAL;

    size_t slash = len;
    for (size_t i = len; i > 0u; i--) {
        if (path[i - 1u] == '/') {
            slash = i - 1u;
            break;
        }
    }

    const char *bstart;
    if (slash == len) {
        if (pcap < 2u) return WUBU_OS_SYMLINK_EBOUND;
        parent[0] = '.';
        parent[1] = '\0';
        bstart = path;
    } else if (slash == 0u) {
        if (pcap < 2u) return WUBU_OS_SYMLINK_EBOUND;
        parent[0] = '/';
        parent[1] = '\0';
        bstart = path + 1;
    } else {
        if (slash + 1u > pcap) return WUBU_OS_SYMLINK_EBOUND;
        memcpy(parent, path, slash);
        parent[slash] = '\0';
        bstart = path + slash + 1u;
    }

    size_t blen = len - (size_t)(bstart - path);
    if (blen == 0u || blen + 1u > bcap) return WUBU_OS_SYMLINK_EINVAL;
    if ((blen == 1u && bstart[0] == '.') ||
        (blen == 2u && bstart[0] == '.' && bstart[1] == '.'))
        return WUBU_OS_SYMLINK_EINVAL;
    memcpy(base, bstart, blen);
    base[blen] = '\0';
    return WUBU_OS_SYMLINK_OK;
}

static bool is_within(const char *root, const char *candidate)
{
    size_t rlen = strlen(root);
    if (rlen == 0u) return false;
    if (rlen == 1u && root[0] == '/') return candidate[0] == '/';
    if (strncmp(root, candidate, rlen) != 0) return false;
    return candidate[rlen] == '\0' || candidate[rlen] == '/';
}

static void pop_component(char *path)
{
    size_t len = strlen(path);
    if (len <= 1u) return;
    while (len > 1u && path[len - 1u] != '/') len--;
    if (len > 1u) len--;
    path[len] = '\0';
}

/*
 * Resolve an absolute path by walking components: existing symlinks are
 * expanded (bounded by max_hops), "." and ".." are applied to the accumulated
 * result, and missing trailing components are kept lexically.  The output is a
 * canonical-enough absolute path that can be checked against the view root.
 */
static int resolve_path(const char *abs_in, uint32_t max_hops,
                        char *out, size_t out_cap)
{
    if (!abs_in || abs_in[0] != '/' || !out || out_cap == 0u)
        return WUBU_OS_SYMLINK_EINVAL;
    size_t in_len = strlen(abs_in);
    if (in_len + 1u > WUBU_OS_SYMLINK_PATH_MAX)
        return WUBU_OS_SYMLINK_EBOUND;

    char pending[WUBU_OS_SYMLINK_PATH_MAX];
    memcpy(pending, abs_in, in_len + 1u);

    char acc[WUBU_OS_SYMLINK_PATH_MAX];
    acc[0] = '/';
    acc[1] = '\0';

    uint32_t hops = 0u;
    for (;;) {
        char *p = pending;
        while (*p == '/') p++;
        if (*p == '\0') break;

        const char *slash = strchr(p, '/');
        size_t clen = slash ? (size_t)(slash - p) : strlen(p);
        if (clen >= WUBU_OS_SYMLINK_PATH_MAX) return WUBU_OS_SYMLINK_EBOUND;

        char comp[WUBU_OS_SYMLINK_PATH_MAX];
        memcpy(comp, p, clen);
        comp[clen] = '\0';
        const char *rest = p + clen;

        if (strcmp(comp, ".") == 0) {
            memmove(pending, rest, strlen(rest) + 1u);
            continue;
        }
        if (strcmp(comp, "..") == 0) {
            pop_component(acc);
            memmove(pending, rest, strlen(rest) + 1u);
            continue;
        }

        char candidate[WUBU_OS_SYMLINK_PATH_MAX];
        int jrc = join_paths(acc, comp, candidate, sizeof(candidate));
        if (jrc != WUBU_OS_SYMLINK_OK) return jrc;

        struct stat st;
        int ls = lstat(candidate, &st);
        if (ls == 0 && S_ISLNK(st.st_mode)) {
            hops++;
            if (hops > max_hops) return WUBU_OS_SYMLINK_EBOUND;

            char target[WUBU_OS_SYMLINK_PATH_MAX];
            ssize_t n = readlink(candidate, target, sizeof(target) - 1u);
            if (n < 0) return WUBU_OS_SYMLINK_EIO;
            if ((size_t)n == sizeof(target) - 1u) return WUBU_OS_SYMLINK_EBOUND;
            target[n] = '\0';

            char rest_copy[WUBU_OS_SYMLINK_PATH_MAX];
            size_t rlen = strlen(rest);
            if (rlen + 1u > sizeof(rest_copy)) return WUBU_OS_SYMLINK_EBOUND;
            memcpy(rest_copy, rest, rlen + 1u);

            size_t tlen = (size_t)n;
            if (target[0] == '/') {
                acc[0] = '/';
                acc[1] = '\0';
            }
            if (tlen + 1u + rlen + 1u > sizeof(pending))
                return WUBU_OS_SYMLINK_EBOUND;
            memcpy(pending, target, tlen);
            pending[tlen] = '/';
            memcpy(pending + tlen + 1u, rest_copy, rlen + 1u);
            continue;
        }
        if (ls != 0 && errno != ENOENT && errno != ENOTDIR)
            return WUBU_OS_SYMLINK_EIO;

        memmove(acc, candidate, strlen(candidate) + 1u);
        memmove(pending, rest, strlen(rest) + 1u);
    }

    size_t out_len = strlen(acc);
    if (out_len + 1u > out_cap) return WUBU_OS_SYMLINK_EBOUND;
    memcpy(out, acc, out_len + 1u);
    return WUBU_OS_SYMLINK_OK;
}

static uint64_t fnv1a_mix(uint64_t h, const void *data, size_t len)
{
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= SYMLINK_FNV_PRIME;
    }
    return h;
}

static uint64_t hash_decision(uint64_t prev, const WuBuOSSymlinkDecision *d)
{
    uint64_t h = prev;
    h = fnv1a_mix(h, &d->seq, sizeof(d->seq));
    h = fnv1a_mix(h, &d->op, sizeof(d->op));
    h = fnv1a_mix(h, &d->verdict, sizeof(d->verdict));
    h = fnv1a_mix(h, &d->reason, sizeof(d->reason));
    h = fnv1a_mix(h, &d->caller_task, sizeof(d->caller_task));
    h = fnv1a_mix(h, &d->owner_task, sizeof(d->owner_task));
    h = fnv1a_mix(h, d->link_path, strlen(d->link_path));
    h = fnv1a_mix(h, d->resolved, strlen(d->resolved));
    return h;
}

static void record_decision(WuBuOSSymlinkEngine *engine, uint8_t op,
                            uint8_t verdict, uint8_t reason,
                            uint32_t caller_task, uint32_t owner_task,
                            const char *link_path, const char *resolved,
                            WuBuOSSymlinkDecision *out)
{
    WuBuOSSymlinkDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = ++engine->next_seq;
    d.op = op;
    d.verdict = verdict;
    d.reason = reason;
    d.caller_task = caller_task;
    d.owner_task = owner_task;
    copy_str(d.link_path, sizeof(d.link_path), link_path ? link_path : "");
    copy_str(d.resolved, sizeof(d.resolved), resolved ? resolved : "");
    d.chain_digest = hash_decision(engine->chain_digest, &d);
    engine->chain_digest = d.chain_digest;

    uint32_t pos;
    if (engine->trace_count < engine->trace_cap) {
        pos = (engine->trace_head + engine->trace_count) % engine->trace_cap;
        engine->trace_count++;
    } else {
        pos = engine->trace_head;
        engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
    }
    engine->trace[pos] = d;

    engine->stats.requests++;
    engine->stats.trace_records++;
    engine->stats.chain_digest = engine->chain_digest;
    if (verdict == WUBU_OS_SYMLINK_VERDICT_ALLOW) {
        engine->stats.allowed++;
    } else {
        engine->stats.denied++;
        if (reason == WUBU_OS_SYMLINK_REASON_ESCAPE)
            engine->stats.escapes_denied++;
        else if (reason == WUBU_OS_SYMLINK_REASON_CROSS_TASK_STICKY)
            engine->stats.cross_task_denied++;
        else if (reason == WUBU_OS_SYMLINK_REASON_UID_STICKY)
            engine->stats.uid_sticky_denied++;
        else if (reason == WUBU_OS_SYMLINK_REASON_CHAIN_BOUND)
            engine->stats.chain_bound_denied++;
    }
    if (out) *out = d;
}

static uint32_t lookup_owner(const WuBuOSSymlinkEngine *engine,
                             const char *link_full)
{
    for (uint32_t i = 0; i < engine->owner_count; i++) {
        uint32_t pos = (engine->owner_head + i) % engine->owner_cap;
        if (strcmp(engine->owner_links[pos], link_full) == 0)
            return engine->owner_tasks[pos];
    }
    return 0u;
}

static void remember_owner(WuBuOSSymlinkEngine *engine, const char *link_full,
                           uint32_t task_id)
{
    if (!engine->owner_links || !engine->owner_tasks || engine->owner_cap == 0u)
        return;
    uint32_t pos;
    if (engine->owner_count < engine->owner_cap) {
        pos = (engine->owner_head + engine->owner_count) % engine->owner_cap;
        engine->owner_count++;
    } else {
        pos = engine->owner_head;
        engine->owner_head = (engine->owner_head + 1u) % engine->owner_cap;
    }
    copy_str(engine->owner_links[pos], WUBU_OS_SYMLINK_PATH_MAX, link_full);
    engine->owner_tasks[pos] = task_id;
}

static bool valid_view(const WuBuOSSymlinkView *view)
{
    return view && view->root[0] == '/';
}

static int evaluate_create(WuBuOSSymlinkEngine *engine,
                           const WuBuOSSymlinkView *view,
                           const char *link_path, const char *target,
                           char *out_resolved, size_t out_cap,
                           WuBuOSSymlinkDecision *out,
                           char *out_link_full, size_t out_link_cap)
{
    if (!engine || !engine->ready) return WUBU_OS_SYMLINK_EINVAL;
    if (!valid_view(view)) return WUBU_OS_SYMLINK_EINVAL;

    char root_real[WUBU_OS_SYMLINK_PATH_MAX];
    int rc = canonicalize_dir(view->root, root_real, sizeof(root_real));
    if (rc != WUBU_OS_SYMLINK_OK) return rc;

    char parent[WUBU_OS_SYMLINK_PATH_MAX];
    char base[WUBU_OS_SYMLINK_PATH_MAX];
    rc = split_parent(link_path, parent, sizeof(parent), base, sizeof(base));
    if (rc != WUBU_OS_SYMLINK_OK) return rc;

    char parent_real[WUBU_OS_SYMLINK_PATH_MAX];
    rc = canonicalize_dir(parent, parent_real, sizeof(parent_real));
    if (rc != WUBU_OS_SYMLINK_OK) return rc;

    char link_full[WUBU_OS_SYMLINK_PATH_MAX];
    rc = join_paths(parent_real, base, link_full, sizeof(link_full));
    if (rc != WUBU_OS_SYMLINK_OK) return rc;

    if (!is_within(root_real, parent_real) || !is_within(root_real, link_full)) {
        record_decision(engine, WUBU_OS_SYMLINK_OP_CREATE,
                        WUBU_OS_SYMLINK_VERDICT_DENY,
                        WUBU_OS_SYMLINK_REASON_OUTSIDE_VIEW, view->task_id, 0u,
                        link_full, parent_real, out);
        return WUBU_OS_SYMLINK_EDENIED;
    }

    if (!target || target[0] == '\0') {
        record_decision(engine, WUBU_OS_SYMLINK_OP_CREATE,
                        WUBU_OS_SYMLINK_VERDICT_DENY,
                        WUBU_OS_SYMLINK_REASON_INVALID, view->task_id, 0u,
                        link_full, "", out);
        return WUBU_OS_SYMLINK_EINVAL;
    }

    char candidate[WUBU_OS_SYMLINK_PATH_MAX];
    if (target[0] == '/')
        rc = copy_bounded(candidate, sizeof(candidate), target);
    else
        rc = join_paths(parent_real, target, candidate, sizeof(candidate));
    if (rc != WUBU_OS_SYMLINK_OK) {
        uint8_t reason = (rc == WUBU_OS_SYMLINK_EBOUND)
                             ? WUBU_OS_SYMLINK_REASON_CHAIN_BOUND
                             : WUBU_OS_SYMLINK_REASON_INVALID;
        record_decision(engine, WUBU_OS_SYMLINK_OP_CREATE,
                        WUBU_OS_SYMLINK_VERDICT_DENY, reason, view->task_id,
                        0u, link_full, candidate, out);
        return rc;
    }

    char resolved[WUBU_OS_SYMLINK_PATH_MAX];
    rc = resolve_path(candidate, engine->cfg.max_link_hops, resolved,
                      sizeof(resolved));
    if (rc != WUBU_OS_SYMLINK_OK) {
        uint8_t reason = (rc == WUBU_OS_SYMLINK_EBOUND)
                             ? WUBU_OS_SYMLINK_REASON_CHAIN_BOUND
                             : WUBU_OS_SYMLINK_REASON_INVALID;
        record_decision(engine, WUBU_OS_SYMLINK_OP_CREATE,
                        WUBU_OS_SYMLINK_VERDICT_DENY, reason, view->task_id,
                        0u, link_full, resolved, out);
        return (rc == WUBU_OS_SYMLINK_EBOUND) ? WUBU_OS_SYMLINK_EDENIED : rc;
    }

    if (!is_within(root_real, resolved)) {
        record_decision(engine, WUBU_OS_SYMLINK_OP_CREATE,
                        WUBU_OS_SYMLINK_VERDICT_DENY,
                        WUBU_OS_SYMLINK_REASON_ESCAPE, view->task_id, 0u,
                        link_full, resolved, out);
        return WUBU_OS_SYMLINK_EDENIED;
    }

    record_decision(engine, WUBU_OS_SYMLINK_OP_CREATE,
                    WUBU_OS_SYMLINK_VERDICT_ALLOW, WUBU_OS_SYMLINK_REASON_OK,
                    view->task_id, 0u, link_full, resolved, out);
    if (out_resolved && out_cap > 0u) copy_str(out_resolved, out_cap, resolved);
    if (out_link_full && out_link_cap > 0u)
        copy_str(out_link_full, out_link_cap, link_full);
    return WUBU_OS_SYMLINK_OK;
}

static int evaluate_follow(WuBuOSSymlinkEngine *engine,
                           const WuBuOSSymlinkView *view,
                           const char *link_path,
                           const WuBuOSSymlinkMeta *meta,
                           char *out_resolved, size_t out_cap,
                           WuBuOSSymlinkDecision *out)
{
    if (!engine || !engine->ready) return WUBU_OS_SYMLINK_EINVAL;
    if (!valid_view(view)) return WUBU_OS_SYMLINK_EINVAL;

    char root_real[WUBU_OS_SYMLINK_PATH_MAX];
    int rc = canonicalize_dir(view->root, root_real, sizeof(root_real));
    if (rc != WUBU_OS_SYMLINK_OK) return rc;

    char parent[WUBU_OS_SYMLINK_PATH_MAX];
    char base[WUBU_OS_SYMLINK_PATH_MAX];
    rc = split_parent(link_path, parent, sizeof(parent), base, sizeof(base));
    if (rc != WUBU_OS_SYMLINK_OK) return rc;

    char parent_real[WUBU_OS_SYMLINK_PATH_MAX];
    rc = canonicalize_dir(parent, parent_real, sizeof(parent_real));
    if (rc != WUBU_OS_SYMLINK_OK) return rc;

    char link_full[WUBU_OS_SYMLINK_PATH_MAX];
    rc = join_paths(parent_real, base, link_full, sizeof(link_full));
    if (rc != WUBU_OS_SYMLINK_OK) return rc;

    if (!is_within(root_real, parent_real) || !is_within(root_real, link_full)) {
        record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                        WUBU_OS_SYMLINK_VERDICT_DENY,
                        WUBU_OS_SYMLINK_REASON_OUTSIDE_VIEW, view->task_id, 0u,
                        link_full, parent_real, out);
        return WUBU_OS_SYMLINK_EDENIED;
    }

    struct stat lst;
    if (lstat(link_full, &lst) != 0) {
        uint8_t reason = (errno == ENOENT || errno == ENOTDIR)
                             ? WUBU_OS_SYMLINK_REASON_MISSING
                             : WUBU_OS_SYMLINK_REASON_IO;
        record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                        WUBU_OS_SYMLINK_VERDICT_DENY, reason, view->task_id, 0u,
                        link_full, "", out);
        return (reason == WUBU_OS_SYMLINK_REASON_MISSING)
                   ? WUBU_OS_SYMLINK_ENOENT
                   : WUBU_OS_SYMLINK_EIO;
    }
    if (!S_ISLNK(lst.st_mode)) {
        record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                        WUBU_OS_SYMLINK_VERDICT_DENY,
                        WUBU_OS_SYMLINK_REASON_INVALID, view->task_id, 0u,
                        link_full, "", out);
        return WUBU_OS_SYMLINK_EINVAL;
    }

    char target[WUBU_OS_SYMLINK_PATH_MAX];
    ssize_t n = readlink(link_full, target, sizeof(target) - 1u);
    if (n < 0) {
        record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                        WUBU_OS_SYMLINK_VERDICT_DENY,
                        WUBU_OS_SYMLINK_REASON_IO, view->task_id, 0u,
                        link_full, "", out);
        return WUBU_OS_SYMLINK_EIO;
    }
    if ((size_t)n == sizeof(target) - 1u) {
        record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                        WUBU_OS_SYMLINK_VERDICT_DENY,
                        WUBU_OS_SYMLINK_REASON_CHAIN_BOUND, view->task_id, 0u,
                        link_full, "", out);
        return WUBU_OS_SYMLINK_EDENIED;
    }
    target[n] = '\0';

    WuBuOSSymlinkMeta m;
    memset(&m, 0, sizeof(m));
    if (meta) {
        m = *meta;
        if (m.owner_task_id == 0u)
            m.owner_task_id = lookup_owner(engine, link_full);
    } else {
        struct stat pst;
        if (stat(parent_real, &pst) != 0) {
            record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                            WUBU_OS_SYMLINK_VERDICT_DENY,
                            WUBU_OS_SYMLINK_REASON_IO, view->task_id, 0u,
                            link_full, target, out);
            return WUBU_OS_SYMLINK_EIO;
        }
        m.owner_task_id = lookup_owner(engine, link_full);
        m.owner_uid = (uint32_t)lst.st_uid;
        m.follower_uid = view->uid;
        m.dir_owner_uid = (uint32_t)pst.st_uid;
        m.dir_mode = (uint32_t)pst.st_mode;
    }

    bool sticky = (m.dir_mode & (uint32_t)S_ISVTX) != 0u;
    bool world_writable = (m.dir_mode & (uint32_t)S_IWOTH) != 0u;
    if (engine->cfg.enforce_sticky_protection && sticky && world_writable) {
        if (m.owner_task_id != 0u && m.owner_task_id != view->task_id) {
            record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                            WUBU_OS_SYMLINK_VERDICT_DENY,
                            WUBU_OS_SYMLINK_REASON_CROSS_TASK_STICKY,
                            view->task_id, m.owner_task_id, link_full, target,
                            out);
            return WUBU_OS_SYMLINK_EDENIED;
        }
        if (m.owner_uid != m.follower_uid && m.owner_uid != m.dir_owner_uid) {
            record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                            WUBU_OS_SYMLINK_VERDICT_DENY,
                            WUBU_OS_SYMLINK_REASON_UID_STICKY, view->task_id,
                            m.owner_task_id, link_full, target, out);
            return WUBU_OS_SYMLINK_EDENIED;
        }
    }

    char candidate[WUBU_OS_SYMLINK_PATH_MAX];
    if (target[0] == '/')
        rc = copy_bounded(candidate, sizeof(candidate), target);
    else
        rc = join_paths(parent_real, target, candidate, sizeof(candidate));
    if (rc != WUBU_OS_SYMLINK_OK) {
        uint8_t reason = (rc == WUBU_OS_SYMLINK_EBOUND)
                             ? WUBU_OS_SYMLINK_REASON_CHAIN_BOUND
                             : WUBU_OS_SYMLINK_REASON_INVALID;
        record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                        WUBU_OS_SYMLINK_VERDICT_DENY, reason, view->task_id,
                        m.owner_task_id, link_full, candidate, out);
        return rc;
    }

    char resolved[WUBU_OS_SYMLINK_PATH_MAX];
    rc = resolve_path(candidate, engine->cfg.max_link_hops, resolved,
                      sizeof(resolved));
    if (rc != WUBU_OS_SYMLINK_OK) {
        uint8_t reason = (rc == WUBU_OS_SYMLINK_EBOUND)
                             ? WUBU_OS_SYMLINK_REASON_CHAIN_BOUND
                             : WUBU_OS_SYMLINK_REASON_INVALID;
        record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                        WUBU_OS_SYMLINK_VERDICT_DENY, reason, view->task_id,
                        m.owner_task_id, link_full, resolved, out);
        return (rc == WUBU_OS_SYMLINK_EBOUND) ? WUBU_OS_SYMLINK_EDENIED : rc;
    }

    if (!is_within(root_real, resolved)) {
        record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                        WUBU_OS_SYMLINK_VERDICT_DENY,
                        WUBU_OS_SYMLINK_REASON_ESCAPE, view->task_id,
                        m.owner_task_id, link_full, resolved, out);
        return WUBU_OS_SYMLINK_EDENIED;
    }

    record_decision(engine, WUBU_OS_SYMLINK_OP_FOLLOW,
                    WUBU_OS_SYMLINK_VERDICT_ALLOW, WUBU_OS_SYMLINK_REASON_OK,
                    view->task_id, m.owner_task_id, link_full, resolved, out);
    if (out_resolved && out_cap > 0u) copy_str(out_resolved, out_cap, resolved);
    return WUBU_OS_SYMLINK_OK;
}

void wubu_os_symlink_default_config(WuBuOSSymlinkConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_link_hops = 40u;
    cfg->trace_capacity = 128u;
    cfg->owner_capacity = 128u;
    cfg->enforce_sticky_protection = true;
}

int wubu_os_symlink_validate_config(const WuBuOSSymlinkConfig *cfg)
{
    if (!cfg) return WUBU_OS_SYMLINK_EINVAL;
    if (cfg->max_link_hops == 0u) return WUBU_OS_SYMLINK_EINVAL;
    if (cfg->trace_capacity == 0u) return WUBU_OS_SYMLINK_EINVAL;
    if (cfg->owner_capacity == 0u) return WUBU_OS_SYMLINK_EINVAL;
    return WUBU_OS_SYMLINK_OK;
}

int wubu_os_symlink_init(WuBuOSSymlinkEngine *engine,
                         const WuBuOSSymlinkConfig *cfg)
{
    if (!engine) return WUBU_OS_SYMLINK_EINVAL;
    memset(engine, 0, sizeof(*engine));

    WuBuOSSymlinkConfig use;
    if (cfg) {
        use = *cfg;
    } else {
        wubu_os_symlink_default_config(&use);
    }
    int rc = wubu_os_symlink_validate_config(&use);
    if (rc != WUBU_OS_SYMLINK_OK) return rc;

    engine->cfg = use;
    engine->trace = (WuBuOSSymlinkDecision *)calloc(
        use.trace_capacity, sizeof(*engine->trace));
    engine->owner_links = calloc(use.owner_capacity,
                                 sizeof(*engine->owner_links));
    engine->owner_tasks = (uint32_t *)calloc(use.owner_capacity,
                                             sizeof(*engine->owner_tasks));
    if (!engine->trace || !engine->owner_links || !engine->owner_tasks) {
        wubu_os_symlink_destroy(engine);
        return WUBU_OS_SYMLINK_ENOMEM;
    }
    engine->trace_cap = use.trace_capacity;
    engine->owner_cap = use.owner_capacity;
    engine->chain_digest = SYMLINK_FNV_OFFSET;
    engine->ready = true;
    return WUBU_OS_SYMLINK_OK;
}

void wubu_os_symlink_destroy(WuBuOSSymlinkEngine *engine)
{
    if (!engine) return;
    free(engine->trace);
    free(engine->owner_links);
    free(engine->owner_tasks);
    memset(engine, 0, sizeof(*engine));
}

int wubu_os_symlink_check_create(WuBuOSSymlinkEngine *engine,
                                 const WuBuOSSymlinkView *view,
                                 const char *link_path,
                                 const char *target,
                                 char *out_resolved, size_t out_cap,
                                 WuBuOSSymlinkDecision *out)
{
    return evaluate_create(engine, view, link_path, target, out_resolved,
                           out_cap, out, NULL, 0u);
}

int wubu_os_symlink_check_follow(WuBuOSSymlinkEngine *engine,
                                 const WuBuOSSymlinkView *view,
                                 const char *link_path,
                                 const WuBuOSSymlinkMeta *meta,
                                 char *out_resolved, size_t out_cap,
                                 WuBuOSSymlinkDecision *out)
{
    return evaluate_follow(engine, view, link_path, meta, out_resolved, out_cap,
                           out);
}

int wubu_os_symlink_create(WuBuOSSymlinkEngine *engine,
                           const WuBuOSSymlinkView *view,
                           const char *link_path,
                           const char *target,
                           char *out_resolved, size_t out_cap,
                           WuBuOSSymlinkDecision *out)
{
    char link_full[WUBU_OS_SYMLINK_PATH_MAX];
    int rc = evaluate_create(engine, view, link_path, target, out_resolved,
                             out_cap, out, link_full, sizeof(link_full));
    if (rc != WUBU_OS_SYMLINK_OK) return rc;

    if (symlink(target, link_full) != 0) {
        int err = errno;
        if (err == EEXIST) return WUBU_OS_SYMLINK_EEXIST;
        if (err == ENOENT) return WUBU_OS_SYMLINK_ENOENT;
        return WUBU_OS_SYMLINK_EIO;
    }
    remember_owner(engine, link_full, view->task_id);
    return WUBU_OS_SYMLINK_OK;
}

int wubu_os_symlink_follow(WuBuOSSymlinkEngine *engine,
                           const WuBuOSSymlinkView *view,
                           const char *link_path,
                           char *out_resolved, size_t out_cap,
                           WuBuOSSymlinkDecision *out)
{
    return evaluate_follow(engine, view, link_path, NULL, out_resolved, out_cap,
                           out);
}

const WuBuOSSymlinkDecision *
wubu_os_symlink_trace_get(const WuBuOSSymlinkEngine *engine, uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_symlink_trace_count(const WuBuOSSymlinkEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

uint64_t wubu_os_symlink_trace_digest(const WuBuOSSymlinkEngine *engine)
{
    if (!engine) return 0u;
    return engine->chain_digest;
}

void wubu_os_symlink_stats(const WuBuOSSymlinkEngine *engine,
                           WuBuOSSymlinkStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (engine) *out = engine->stats;
}

const char *wubu_os_symlink_reason_name(uint8_t reason)
{
    switch (reason) {
        case WUBU_OS_SYMLINK_REASON_OK: return "ok";
        case WUBU_OS_SYMLINK_REASON_ESCAPE: return "escape";
        case WUBU_OS_SYMLINK_REASON_OUTSIDE_VIEW: return "outside_view";
        case WUBU_OS_SYMLINK_REASON_CROSS_TASK_STICKY: return "cross_task_sticky";
        case WUBU_OS_SYMLINK_REASON_UID_STICKY: return "uid_sticky";
        case WUBU_OS_SYMLINK_REASON_CHAIN_BOUND: return "chain_bound";
        case WUBU_OS_SYMLINK_REASON_INVALID: return "invalid";
        case WUBU_OS_SYMLINK_REASON_MISSING: return "missing";
        case WUBU_OS_SYMLINK_REASON_IO: return "io";
        default: return "unknown";
    }
}

const char *wubu_os_symlink_op_name(uint8_t op)
{
    switch (op) {
        case WUBU_OS_SYMLINK_OP_CREATE: return "create";
        case WUBU_OS_SYMLINK_OP_FOLLOW: return "follow";
        default: return "unknown";
    }
}
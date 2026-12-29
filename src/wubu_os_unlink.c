/*
 * wubu_os_unlink.c -- Harness-mediated file-unlink policy for WuBuOS.
 *
 * See include/wubu_os_unlink.h and docs/WUBUOS_UNLINK.md.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_unlink.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#define UNLINK_FNV_OFFSET 14695981039346656037ULL
#define UNLINK_FNV_PRIME  1099511628211ULL
#define UNLINK_CFG_CEILING (1u << 20)

/* renameat2(2) flag, Linux/openat2-era; a local copy keeps this translation
 * unit buildable on hosts whose headers predate it and on non-Linux hosts. */
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1u << 0)
#endif

/* ==========================================================================
 * Small helpers
 * ========================================================================== */

static int copy_bounded(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return -1;
    if (!src) {
        dst[0] = '\0';
        return 0;
    }
    size_t len = strlen(src);
    if (len >= cap) return -1;
    memcpy(dst, src, len + 1u);
    return 0;
}

static uint64_t fnv64_update(uint64_t hash, const void *data, size_t len)
{
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0u; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= UNLINK_FNV_PRIME;
    }
    return hash;
}

static uint64_t chain_decision(uint64_t hash,
                               const WuBuOSUnlinkDecision *d)
{
    uint64_t head[6];
    head[0] = d->seq;
    head[1] = ((uint64_t)d->task_id << 32) | (uint64_t)d->owner_task;
    head[2] = ((uint64_t)d->verdict << 8) | (uint64_t)d->reason;
    head[3] = d->applied ? 1u : 0u;
    head[4] = 0x554E4C494E4B00ULL; /* "UNLINK\0" domain tag */
    head[5] = 0u;
    hash = fnv64_update(hash, head, sizeof(head));
    hash = fnv64_update(hash, d->relative, strlen(d->relative));
    return hash;
}

static int write_all(int fd, const void *buf, size_t len)
{
    const unsigned char *p = (const unsigned char *)buf;
    while (len > 0u) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int map_errno(int err)
{
    switch (err) {
    case ENOENT:
    case ENOTDIR:
        return WUBU_OS_UNLINK_ENOENT;
    case ELOOP:
        return WUBU_OS_UNLINK_ESYMLINK;
    case EACCES:
    case EPERM:
    case EROFS:
    case EIO:
        return WUBU_OS_UNLINK_EIO;
    case EINVAL:
    case ENAMETOOLONG:
        return WUBU_OS_UNLINK_EINVAL;
    default:
        return WUBU_OS_UNLINK_EIO;
    }
}

/* ==========================================================================
 * Path confinement helpers
 * ========================================================================== */

static bool path_within_root(const char *root, const char *path)
{
    if (!root || !path) return false;
    size_t rlen = strlen(root);
    if (rlen == 0u) return false;
    if (rlen == 1u && root[0] == '/') return path[0] == '/';
    if (strncmp(path, root, rlen) != 0) return false;
    return path[rlen] == '\0' || path[rlen] == '/';
}

/* Lexically normalize an absolute path.  ".." cannot ascend above "/".
 * Returns WUBU_OS_UNLINK_EOUTSIDE when the path attempts to ascend above "/"
 * and WUBU_OS_UNLINK_EINVAL for malformed or non-absolute input. */
static int normalize_abs(const char *in, char *out, size_t cap)
{
    if (!in || !out || cap < 2u) return WUBU_OS_UNLINK_EINVAL;
    size_t len = strlen(in);
    if (len == 0u || in[0] != '/') return WUBU_OS_UNLINK_EINVAL;
    if (len >= WUBU_OS_UNLINK_PATH_MAX) return WUBU_OS_UNLINK_EINVAL;

    char work[WUBU_OS_UNLINK_PATH_MAX];
    memcpy(work, in, len + 1u);

    size_t out_len = 0u;
    out[0] = '\0';
    const char *p = work;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != '/') p++;
        size_t clen = (size_t)(p - start);
        if (clen == 1u && start[0] == '.') continue;
        if (clen == 2u && start[0] == '.' && start[1] == '.') {
            if (out_len == 0u) return WUBU_OS_UNLINK_EOUTSIDE;
            while (out_len > 0u && out[out_len - 1u] != '/') out_len--;
            if (out_len > 0u) out_len--;
            out[out_len] = '\0';
            continue;
        }
        if (out_len + 1u + clen >= cap) return WUBU_OS_UNLINK_EINVAL;
        out[out_len++] = '/';
        memcpy(out + out_len, start, clen);
        out_len += clen;
        out[out_len] = '\0';
    }
    if (out_len == 0u) {
        out[0] = '/';
        out[1] = '\0';
    }
    return WUBU_OS_UNLINK_OK;
}

/* Resolve the caller-supplied path against the task's allowed view:
 * relative inputs are rooted at the view, absolute inputs must land inside it.
 * The result is a lexically normalized absolute path plus its view-relative
 * counterpart.  Symlinks are never resolved here; the anchored walk does that. */
static int resolve_in_view(const char *view, const char *input,
                           char *abs_out, size_t abs_cap,
                           char *rel_out, size_t rel_cap)
{
    if (!view || !input || input[0] == '\0') return WUBU_OS_UNLINK_EINVAL;
    char joined[WUBU_OS_UNLINK_PATH_MAX];
    const char *raw = input;
    if (input[0] != '/') {
        int n = snprintf(joined, sizeof(joined), "%s/%s", view, input);
        if (n < 0 || (size_t)n >= sizeof(joined)) return WUBU_OS_UNLINK_EINVAL;
        raw = joined;
    }
    int rc = normalize_abs(raw, abs_out, abs_cap);
    if (rc != WUBU_OS_UNLINK_OK) return rc;
    if (!path_within_root(view, abs_out)) return WUBU_OS_UNLINK_EOUTSIDE;
    if (strcmp(view, abs_out) == 0) return WUBU_OS_UNLINK_EDIR;

    size_t vlen = strlen(view);
    size_t off = vlen + (vlen == 1u ? 0u : 1u);
    const char *rel = abs_out + off;
    if (strlen(rel) >= rel_cap) return WUBU_OS_UNLINK_EINVAL;
    memcpy(rel_out, rel, strlen(rel) + 1u);
    return WUBU_OS_UNLINK_OK;
}

/* Walk every parent component of a view-relative path through an anchored
 * directory descriptor, refusing to traverse any symlink or non-directory.
 * On success parent_fd_out owns an fd to the immediate parent directory. */
static int walk_parents(int root_fd, const char *rel,
                        int *parent_fd_out, char *leaf, size_t leaf_cap,
                        char *rel_parent, size_t rel_parent_cap)
{
    if (root_fd < 0 || !rel || rel[0] == '\0') return WUBU_OS_UNLINK_EINVAL;
    const char *slash = strrchr(rel, '/');
    size_t parent_len = slash ? (size_t)(slash - rel) : 0u;
    const char *leaf_src = slash ? slash + 1 : rel;
    size_t leaf_len = strlen(leaf_src);
    if (leaf_len == 0u || leaf_len >= leaf_cap) return WUBU_OS_UNLINK_EINVAL;
    if (leaf_len == 1u && leaf_src[0] == '.') return WUBU_OS_UNLINK_EINVAL;
    if (leaf_len == 2u && leaf_src[0] == '.' && leaf_src[1] == '.')
        return WUBU_OS_UNLINK_EINVAL;
    memcpy(leaf, leaf_src, leaf_len + 1u);
    if (parent_len >= rel_parent_cap) return WUBU_OS_UNLINK_EINVAL;
    if (parent_len > 0u) memcpy(rel_parent, rel, parent_len);
    rel_parent[parent_len] = '\0';

    int cur = dup(root_fd);
    if (cur < 0) return WUBU_OS_UNLINK_EIO;

    const char *p = rel;
    const char *end = rel + parent_len;
    char comp[WUBU_OS_UNLINK_PATH_MAX];
    while (p < end) {
        while (p < end && *p == '/') p++;
        if (p >= end) break;
        const char *start = p;
        while (p < end && *p != '/') p++;
        size_t clen = (size_t)(p - start);
        if (clen == 0u || clen >= sizeof(comp)) {
            (void)close(cur);
            return WUBU_OS_UNLINK_EINVAL;
        }
        memcpy(comp, start, clen);
        comp[clen] = '\0';

        struct stat st;
        if (fstatat(cur, comp, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            int err = errno;
            (void)close(cur);
            return map_errno(err);
        }
        if (S_ISLNK(st.st_mode)) {
            (void)close(cur);
            return WUBU_OS_UNLINK_ESYMLINK;
        }
        if (!S_ISDIR(st.st_mode)) {
            (void)close(cur);
            return WUBU_OS_UNLINK_ENOENT;
        }
        int next = openat(cur, comp,
                          O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        if (next < 0) {
            int err = errno;
            (void)close(cur);
            if (err == ELOOP) return WUBU_OS_UNLINK_ESYMLINK;
            return map_errno(err);
        }
        (void)close(cur);
        cur = next;
    }
    *parent_fd_out = cur;
    return WUBU_OS_UNLINK_OK;
}

/* Fail-closed check whether a leaf symlink target lands outside the view. */
static bool leaf_symlink_escapes(const char *view, const char *rel_parent,
                                 const char *target)
{
    char joined[WUBU_OS_UNLINK_PATH_MAX * 2u];
    char norm[WUBU_OS_UNLINK_PATH_MAX];
    int n;
    if (target[0] == '/') {
        n = snprintf(joined, sizeof(joined), "%s", target);
    } else if (rel_parent[0] != '\0') {
        n = snprintf(joined, sizeof(joined), "%s/%s/%s", view, rel_parent,
                     target);
    } else {
        n = snprintf(joined, sizeof(joined), "%s/%s", view, target);
    }
    if (n < 0 || (size_t)n >= sizeof(joined)) return true;
    if (normalize_abs(joined, norm, sizeof(norm)) != WUBU_OS_UNLINK_OK)
        return true;
    if (!path_within_root(view, norm)) return true;
    if (strcmp(view, norm) == 0) return true;
    return false;
}

/* ==========================================================================
 * Task and ownership tables
 * ========================================================================== */

static WuBuOSUnlinkTaskEntry *find_task(WuBuOSUnlinkEngine *engine,
                                        uint32_t task_id)
{
    for (uint32_t i = 0u; i < engine->task_cap; i++) {
        WuBuOSUnlinkTaskEntry *t = &engine->tasks[i];
        if (t->used && t->task_id == task_id) return t;
    }
    return NULL;
}

static WuBuOSUnlinkOwnedEntry *find_owned_by_path(WuBuOSUnlinkEngine *engine,
                                                  const char *abs_path)
{
    for (uint32_t i = 0u; i < engine->owned_cap; i++) {
        WuBuOSUnlinkOwnedEntry *o = &engine->owned[i];
        if (o->used && strcmp(o->abs_path, abs_path) == 0) return o;
    }
    return NULL;
}

static WuBuOSUnlinkOwnedEntry *find_owned_by_inode(WuBuOSUnlinkEngine *engine,
                                                   uint64_t dev,
                                                   uint64_t ino)
{
    for (uint32_t i = 0u; i < engine->owned_cap; i++) {
        WuBuOSUnlinkOwnedEntry *o = &engine->owned[i];
        if (o->used && o->dev == dev && o->ino == ino) return o;
    }
    return NULL;
}

static void release_owned_by_path(WuBuOSUnlinkEngine *engine,
                                  const char *abs_path)
{
    WuBuOSUnlinkOwnedEntry *o = find_owned_by_path(engine, abs_path);
    if (!o) return;
    memset(o, 0, sizeof(*o));
    if (engine->owned_count > 0u) engine->owned_count--;
}

/* ==========================================================================
 * Decision trace and journal
 * ========================================================================== */

static void json_escape(const char *src, char *dst, size_t cap)
{
    size_t pos = 0u;
    if (!dst || cap == 0u) return;
    for (const unsigned char *p = (const unsigned char *)src;
         p && *p && pos + 7u < cap; p++) {
        if (*p == '"' || *p == '\\') {
            dst[pos++] = '\\';
            dst[pos++] = (char)*p;
        } else if (*p < 0x20u) {
            pos += (size_t)snprintf(dst + pos, cap - pos, "\\u%04x",
                                    (unsigned int)*p);
        } else {
            dst[pos++] = (char)*p;
        }
    }
    dst[pos < cap ? pos : cap - 1u] = '\0';
}

static void journal_write_decision(WuBuOSUnlinkEngine *engine,
                                   const WuBuOSUnlinkDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) return;
    const char *verdict = d->verdict == WUBU_OS_UNLINK_VERDICT_ALLOW
        ? "allow" : "deny";
    char esc_path[WUBU_OS_UNLINK_PATH_MAX * 2u];
    char esc_rel[WUBU_OS_UNLINK_PATH_MAX * 2u];
    json_escape(d->path, esc_path, sizeof(esc_path));
    json_escape(d->relative, esc_rel, sizeof(esc_rel));

    char line[WUBU_OS_UNLINK_PATH_MAX * 4u + 256u];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"task\":%u,\"owner\":%u,"
                     "\"verdict\":\"%s\",\"reason\":\"%s\",\"applied\":%s,"
                     "\"path\":\"%s\",\"relative\":\"%s\",\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq, d->task_id, d->owner_task,
                     verdict, wubu_os_unlink_reason_name(d->reason),
                     d->applied ? "true" : "false",
                     esc_path, esc_rel,
                     (unsigned long long)d->chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return;
    }
    if (write_all(engine->journal_fd, line, (size_t)n) != 0) {
        engine->stats.journal_write_failures++;
        return;
    }
    if (engine->cfg.sync_on_write && fsync(engine->journal_fd) != 0) {
        engine->stats.journal_write_failures++;
        return;
    }
    engine->stats.journal_records++;
}

static void trace_push(WuBuOSUnlinkEngine *engine,
                       const WuBuOSUnlinkDecision *d)
{
    if (engine->trace_cap > 0u && engine->trace) {
        if (engine->trace_count < engine->trace_cap) {
            uint32_t pos = (engine->trace_head + engine->trace_count)
                           % engine->trace_cap;
            engine->trace[pos] = *d;
            engine->trace_count++;
        } else {
            engine->trace[engine->trace_head] = *d;
            engine->trace_head = (engine->trace_head + 1u)
                                 % engine->trace_cap;
            engine->stats.trace_dropped++;
        }
    }
    engine->stats.trace_records++;
}

static void record_decision(WuBuOSUnlinkEngine *engine,
                            WuBuOSUnlinkDecision *d)
{
    d->seq = ++engine->seq;
    engine->chain_digest = chain_decision(engine->chain_digest, d);
    d->chain_digest = engine->chain_digest;
    engine->stats.chain_digest = engine->chain_digest;

    engine->stats.checks++;
    if (d->verdict == WUBU_OS_UNLINK_VERDICT_ALLOW) engine->stats.allowed++;
    else engine->stats.denied++;
    if (d->applied) engine->stats.removed++;

    switch (d->reason) {
    case WUBU_OS_UNLINK_REASON_OUTSIDE_VIEW:
        engine->stats.outside_attempts++;
        if (d->verdict == WUBU_OS_UNLINK_VERDICT_ALLOW)
            engine->stats.outside_accepted++;
        break;
    case WUBU_OS_UNLINK_REASON_CROSS_TASK:
        engine->stats.cross_task_attempts++;
        if (d->verdict == WUBU_OS_UNLINK_VERDICT_ALLOW)
            engine->stats.cross_task_accepted++;
        break;
    case WUBU_OS_UNLINK_REASON_SYMLINK_ESCAPE:
        engine->stats.symlink_escape_attempts++;
        if (d->verdict == WUBU_OS_UNLINK_VERDICT_ALLOW)
            engine->stats.symlink_escape_accepted++;
        break;
    case WUBU_OS_UNLINK_REASON_NOT_OWNED:
        engine->stats.not_owned_denied++;
        break;
    case WUBU_OS_UNLINK_REASON_DIRECTORY:
        engine->stats.directory_denied++;
        break;
    case WUBU_OS_UNLINK_REASON_IDENTITY_CHANGED:
        engine->stats.identity_changed_denied++;
        break;
    default:
        break;
    }

    trace_push(engine, d);
    journal_write_decision(engine, d);
}

/* ==========================================================================
 * Private capture directory (closes the leaf-swap window)
 * ========================================================================== */

/* Return a captured, verified object to the leaf name.  Never clobbers a name
 * that raced into place: when the platform has no no-replace rename the
 * object stays in the private capture directory instead, so a swapped-in
 * replacement is not hidden by a restore. */
static void restore_capture(WuBuOSUnlinkEngine *engine, const char *token,
                            int parent_fd, const char *leaf)
{
    (void)engine;
    (void)token;
    (void)parent_fd;
    (void)leaf;
#if defined(SYS_renameat2)
    if (syscall(SYS_renameat2, engine->quarantine_fd, token, parent_fd, leaf,
                RENAME_NOREPLACE) == 0) {
        engine->stats.capture_restores++;
    }
#endif
}

/* Move the leaf into the harness-owned capture directory with an atomic
 * renameat(2), verify the captured object's identity there, and only then
 * unlink it *inside* that directory.  A concurrent writer in the leaf's parent
 * directory can no longer swap a different object into the name between the
 * identity check and the unlink: the swapped object is captured, fails the
 * identity check, and is restored instead of being deleted. */
static int capture_unlink(WuBuOSUnlinkEngine *engine, int parent_fd,
                          const char *leaf,
                          const WuBuOSUnlinkOwnedEntry *own,
                          WuBuOSUnlinkDecision *d)
{
    char token[64];
    int n = snprintf(token, sizeof(token), "wubu.%016llx",
                     (unsigned long long)(engine->seq + 1u));
    if (n < 0 || (size_t)n >= sizeof(token)) {
        d->verdict = WUBU_OS_UNLINK_VERDICT_DENY;
        d->reason = WUBU_OS_UNLINK_REASON_IO_ERROR;
        return WUBU_OS_UNLINK_EIO;
    }
    if (renameat(parent_fd, leaf, engine->quarantine_fd, token) != 0) {
        int err = errno;
        d->verdict = WUBU_OS_UNLINK_VERDICT_DENY;
        if (err == ENOENT) {
            d->reason = WUBU_OS_UNLINK_REASON_NOT_FOUND;
            return WUBU_OS_UNLINK_ENOENT;
        }
        d->reason = WUBU_OS_UNLINK_REASON_IO_ERROR;
        return WUBU_OS_UNLINK_EIO;
    }

    struct stat captured;
    bool matched = fstatat(engine->quarantine_fd, token, &captured,
                           AT_SYMLINK_NOFOLLOW) == 0 &&
                   S_ISREG(captured.st_mode) &&
                   (uint64_t)captured.st_dev == own->dev &&
                   (uint64_t)captured.st_ino == own->ino;
    if (!matched) {
        engine->stats.capture_mismatches++;
        restore_capture(engine, token, parent_fd, leaf);
        d->verdict = WUBU_OS_UNLINK_VERDICT_DENY;
        d->reason = WUBU_OS_UNLINK_REASON_IDENTITY_CHANGED;
        return WUBU_OS_UNLINK_ECHANGED;
    }

    if (unlinkat(engine->quarantine_fd, token, 0) != 0) {
        int err = errno;
        restore_capture(engine, token, parent_fd, leaf);
        d->verdict = WUBU_OS_UNLINK_VERDICT_DENY;
        d->reason = (err == ENOENT) ? WUBU_OS_UNLINK_REASON_NOT_FOUND
                                    : WUBU_OS_UNLINK_REASON_IO_ERROR;
        return (err == ENOENT) ? WUBU_OS_UNLINK_ENOENT : WUBU_OS_UNLINK_EIO;
    }
    engine->stats.capture_unlinks++;
    d->applied = true;
    return WUBU_OS_UNLINK_OK;
}

/* ==========================================================================
 * Core evaluation
 * ========================================================================== */

static int evaluate(WuBuOSUnlinkEngine *engine, uint32_t task_id,
                    const char *path, bool apply,
                    WuBuOSUnlinkDecision *out)
{
    WuBuOSUnlinkDecision d;
    memset(&d, 0, sizeof(d));
    d.task_id = task_id;
    d.verdict = WUBU_OS_UNLINK_VERDICT_DENY;
    d.reason = WUBU_OS_UNLINK_REASON_INVALID;

    int code = WUBU_OS_UNLINK_EINVAL;
    int parent_fd = -1;

    if (!engine || !engine->ready || !path) goto record;
    if (path[0] == '\0') goto record;
    if (copy_bounded(d.path, sizeof(d.path), path) != 0) goto record;

    WuBuOSUnlinkTaskEntry *task = find_task(engine, task_id);
    if (!task) {
        d.reason = WUBU_OS_UNLINK_REASON_UNKNOWN_TASK;
        code = WUBU_OS_UNLINK_ETASK;
        goto record;
    }

    char abs[WUBU_OS_UNLINK_PATH_MAX];
    char rel[WUBU_OS_UNLINK_PATH_MAX];
    int rc = resolve_in_view(task->view_real, path, abs, sizeof(abs),
                             rel, sizeof(rel));
    if (rc != WUBU_OS_UNLINK_OK) {
        code = rc;
        if (rc == WUBU_OS_UNLINK_EOUTSIDE)
            d.reason = WUBU_OS_UNLINK_REASON_OUTSIDE_VIEW;
        else if (rc == WUBU_OS_UNLINK_EDIR)
            d.reason = WUBU_OS_UNLINK_REASON_DIRECTORY;
        else if (rc == WUBU_OS_UNLINK_EINVAL)
            d.reason = WUBU_OS_UNLINK_REASON_INVALID;
        else
            d.reason = WUBU_OS_UNLINK_REASON_IO_ERROR;
        goto record;
    }
    (void)copy_bounded(d.path, sizeof(d.path), abs);
    (void)copy_bounded(d.relative, sizeof(d.relative), rel);

    char rel_parent[WUBU_OS_UNLINK_PATH_MAX];
    char leaf[WUBU_OS_UNLINK_PATH_MAX];
    rc = walk_parents(task->root_fd, rel, &parent_fd, leaf, sizeof(leaf),
                      rel_parent, sizeof(rel_parent));
    if (rc != WUBU_OS_UNLINK_OK) {
        code = rc;
        if (rc == WUBU_OS_UNLINK_ESYMLINK)
            d.reason = WUBU_OS_UNLINK_REASON_SYMLINK_ESCAPE;
        else if (rc == WUBU_OS_UNLINK_ENOENT)
            d.reason = WUBU_OS_UNLINK_REASON_NOT_FOUND;
        else if (rc == WUBU_OS_UNLINK_EINVAL)
            d.reason = WUBU_OS_UNLINK_REASON_INVALID;
        else
            d.reason = WUBU_OS_UNLINK_REASON_IO_ERROR;
        goto record;
    }

    struct stat st;
    if (fstatat(parent_fd, leaf, &st, AT_SYMLINK_NOFOLLOW) != 0) {
        int err = errno;
        code = map_errno(err);
        d.reason = (code == WUBU_OS_UNLINK_ENOENT)
            ? WUBU_OS_UNLINK_REASON_NOT_FOUND
            : WUBU_OS_UNLINK_REASON_IO_ERROR;
        goto close_record;
    }

    if (S_ISLNK(st.st_mode)) {
        char target[WUBU_OS_UNLINK_PATH_MAX];
        ssize_t n = readlinkat(parent_fd, leaf, target, sizeof(target) - 1u);
        bool escapes = true;
        if (n >= 0) {
            target[n] = '\0';
            if ((size_t)n < sizeof(target) - 1u)
                escapes = leaf_symlink_escapes(task->view_real, rel_parent,
                                               target);
        }
        if (escapes) {
            d.reason = WUBU_OS_UNLINK_REASON_SYMLINK_ESCAPE;
            code = WUBU_OS_UNLINK_ESYMLINK;
        } else {
            d.reason = WUBU_OS_UNLINK_REASON_NOT_REGULAR;
            code = WUBU_OS_UNLINK_ENOTREG;
        }
        goto close_record;
    }
    if (S_ISDIR(st.st_mode)) {
        d.reason = WUBU_OS_UNLINK_REASON_DIRECTORY;
        code = WUBU_OS_UNLINK_EDIR;
        goto close_record;
    }
    if (!S_ISREG(st.st_mode)) {
        d.reason = WUBU_OS_UNLINK_REASON_NOT_REGULAR;
        code = WUBU_OS_UNLINK_ENOTREG;
        goto close_record;
    }

    uint64_t dev = (uint64_t)st.st_dev;
    uint64_t ino = (uint64_t)st.st_ino;
    WuBuOSUnlinkOwnedEntry *by_path = find_owned_by_path(engine, abs);
    WuBuOSUnlinkOwnedEntry *own = by_path;
    if (own) {
        d.owner_task = own->task_id;
        if (own->task_id != task_id) {
            d.reason = WUBU_OS_UNLINK_REASON_CROSS_TASK;
            code = WUBU_OS_UNLINK_ECROSS;
            goto close_record;
        }
    } else {
        WuBuOSUnlinkOwnedEntry *by_ino = find_owned_by_inode(engine, dev, ino);
        if (by_ino) {
            d.owner_task = by_ino->task_id;
            if (by_ino->task_id != task_id) {
                d.reason = WUBU_OS_UNLINK_REASON_CROSS_TASK;
                code = WUBU_OS_UNLINK_ECROSS;
                goto close_record;
            }
            own = by_ino;
        }
    }
    if (!own) {
        d.owner_task = 0u;
        d.reason = WUBU_OS_UNLINK_REASON_NOT_OWNED;
        code = WUBU_OS_UNLINK_ENOTOWNED;
        goto close_record;
    }
    if (dev != own->dev || ino != own->ino) {
        d.reason = WUBU_OS_UNLINK_REASON_IDENTITY_CHANGED;
        code = WUBU_OS_UNLINK_ECHANGED;
        goto close_record;
    }

    d.verdict = WUBU_OS_UNLINK_VERDICT_ALLOW;
    d.reason = WUBU_OS_UNLINK_REASON_ALLOW_OWNED;
    code = WUBU_OS_UNLINK_OK;

    if (apply) {
        if (engine->quarantine_fd >= 0) {
            code = capture_unlink(engine, parent_fd, leaf, own, &d);
            if (code == WUBU_OS_UNLINK_OK && by_path)
                release_owned_by_path(engine, abs);
        } else if (unlinkat(parent_fd, leaf, 0) != 0) {
            int err = errno;
            code = map_errno(err);
            d.verdict = WUBU_OS_UNLINK_VERDICT_DENY;
            d.reason = (err == ENOENT)
                ? WUBU_OS_UNLINK_REASON_NOT_FOUND
                : WUBU_OS_UNLINK_REASON_IO_ERROR;
        } else {
            d.applied = true;
            if (by_path) release_owned_by_path(engine, abs);
        }
    }

close_record:
    if (parent_fd >= 0) {
        (void)close(parent_fd);
        parent_fd = -1;
    }

record:
    if (engine && engine->ready) {
        record_decision(engine, &d);
    }
    if (out) *out = d;
    return code;
}

/* ==========================================================================
 * Config, lifecycle and registration
 * ========================================================================== */

void wubu_os_unlink_default_cfg(WuBuOSUnlinkCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_tasks = 64u;
    cfg->max_owned_files = 1024u;
    cfg->trace_capacity = 256u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
}

int wubu_os_unlink_validate_cfg(const WuBuOSUnlinkCfg *cfg)
{
    if (!cfg) return WUBU_OS_UNLINK_EINVAL;
    if (cfg->max_tasks == 0u || cfg->max_owned_files == 0u ||
        cfg->trace_capacity == 0u)
        return WUBU_OS_UNLINK_EINVAL;
    if (cfg->max_tasks > UNLINK_CFG_CEILING ||
        cfg->max_owned_files > UNLINK_CFG_CEILING ||
        cfg->trace_capacity > UNLINK_CFG_CEILING)
        return WUBU_OS_UNLINK_EINVAL;
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0')
        return WUBU_OS_UNLINK_EINVAL;
    if (cfg->quarantine_enabled && cfg->quarantine_path[0] == '\0')
        return WUBU_OS_UNLINK_EINVAL;
    return WUBU_OS_UNLINK_OK;
}

int wubu_os_unlink_init(WuBuOSUnlinkEngine *engine,
                        const WuBuOSUnlinkCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_UNLINK_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
    engine->quarantine_fd = -1;

    int rc = wubu_os_unlink_validate_cfg(cfg);
    if (rc != WUBU_OS_UNLINK_OK) return rc;
    engine->cfg = *cfg;

    engine->task_cap = cfg->max_tasks;
    engine->owned_cap = cfg->max_owned_files;
    engine->trace_cap = cfg->trace_capacity;
    engine->tasks = (WuBuOSUnlinkTaskEntry *)calloc(engine->task_cap,
                                                    sizeof(*engine->tasks));
    engine->owned = (WuBuOSUnlinkOwnedEntry *)calloc(engine->owned_cap,
                                                     sizeof(*engine->owned));
    engine->trace = (WuBuOSUnlinkDecision *)calloc(engine->trace_cap,
                                                   sizeof(*engine->trace));
    if (!engine->tasks || !engine->owned || !engine->trace) {
        wubu_os_unlink_destroy(engine);
        return WUBU_OS_UNLINK_ENOMEM;
    }
    if (cfg->journal_enabled) {
        engine->journal_fd = open(cfg->journal_path,
                                  O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (engine->journal_fd < 0) {
            wubu_os_unlink_destroy(engine);
            return WUBU_OS_UNLINK_EJOURNAL;
        }
    }
    if (cfg->quarantine_enabled) {
        int qfd = open(cfg->quarantine_path,
                       O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        struct stat qfd_st;
        struct stat path_st;
        bool ok = qfd >= 0 && fstat(qfd, &qfd_st) == 0 &&
                  S_ISDIR(qfd_st.st_mode) &&
                  stat(cfg->quarantine_path, &path_st) == 0 &&
                  qfd_st.st_dev == path_st.st_dev &&
                  qfd_st.st_ino == path_st.st_ino;
        if (!ok) {
            if (qfd >= 0) (void)close(qfd);
            wubu_os_unlink_destroy(engine);
            return WUBU_OS_UNLINK_EQUARANTINE;
        }
        engine->quarantine_fd = qfd;
    }
    engine->chain_digest = UNLINK_FNV_OFFSET;
    engine->stats.chain_digest = engine->chain_digest;
    engine->ready = true;
    return WUBU_OS_UNLINK_OK;
}

void wubu_os_unlink_destroy(WuBuOSUnlinkEngine *engine)
{
    if (!engine) return;
    for (uint32_t i = 0u; i < engine->task_cap; i++) {
        if (engine->tasks && engine->tasks[i].used &&
            engine->tasks[i].root_fd >= 0) {
            (void)close(engine->tasks[i].root_fd);
            engine->tasks[i].root_fd = -1;
        }
    }
    if (engine->journal_fd >= 0) {
        (void)close(engine->journal_fd);
        engine->journal_fd = -1;
    }
    if (engine->quarantine_fd >= 0) {
        (void)close(engine->quarantine_fd);
        engine->quarantine_fd = -1;
    }
    free(engine->tasks);
    free(engine->owned);
    free(engine->trace);
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
    engine->quarantine_fd = -1;
}

int wubu_os_unlink_task_register(WuBuOSUnlinkEngine *engine, uint32_t task_id,
                                 const char *view_root)
{
    if (!engine || !engine->ready || !view_root || view_root[0] == '\0' ||
        task_id == 0u)
        return WUBU_OS_UNLINK_EINVAL;
    if (find_task(engine, task_id)) return WUBU_OS_UNLINK_EDUP;

    char *resolved = realpath(view_root, NULL);
    if (!resolved) return WUBU_OS_UNLINK_EIO;
    size_t rlen = strlen(resolved);
    if (rlen == 0u || rlen >= WUBU_OS_UNLINK_PATH_MAX) {
        free(resolved);
        return WUBU_OS_UNLINK_EINVAL;
    }
    struct stat st;
    if (stat(resolved, &st) != 0 || !S_ISDIR(st.st_mode)) {
        free(resolved);
        return WUBU_OS_UNLINK_ENOENT;
    }
    int root_fd = open(resolved, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (root_fd < 0) {
        free(resolved);
        return WUBU_OS_UNLINK_EIO;
    }

    WuBuOSUnlinkTaskEntry *slot = NULL;
    for (uint32_t i = 0u; i < engine->task_cap; i++) {
        if (!engine->tasks[i].used) {
            slot = &engine->tasks[i];
            break;
        }
    }
    if (!slot) {
        (void)close(root_fd);
        free(resolved);
        return WUBU_OS_UNLINK_EBOUND;
    }
    memset(slot, 0, sizeof(*slot));
    slot->used = true;
    slot->task_id = task_id;
    slot->root_fd = root_fd;
    memcpy(slot->view_real, resolved, rlen + 1u);
    free(resolved);
    return WUBU_OS_UNLINK_OK;
}

int wubu_os_unlink_task_claim(WuBuOSUnlinkEngine *engine, uint32_t task_id,
                              const char *path)
{
    if (!engine || !engine->ready || !path || path[0] == '\0')
        return WUBU_OS_UNLINK_EINVAL;
    WuBuOSUnlinkTaskEntry *task = find_task(engine, task_id);
    if (!task) return WUBU_OS_UNLINK_ETASK;

    char abs[WUBU_OS_UNLINK_PATH_MAX];
    char rel[WUBU_OS_UNLINK_PATH_MAX];
    int rc = resolve_in_view(task->view_real, path, abs, sizeof(abs),
                             rel, sizeof(rel));
    if (rc != WUBU_OS_UNLINK_OK) return rc;

    int parent_fd = -1;
    char rel_parent[WUBU_OS_UNLINK_PATH_MAX];
    char leaf[WUBU_OS_UNLINK_PATH_MAX];
    rc = walk_parents(task->root_fd, rel, &parent_fd, leaf, sizeof(leaf),
                      rel_parent, sizeof(rel_parent));
    if (rc != WUBU_OS_UNLINK_OK) return rc;

    struct stat st;
    if (fstatat(parent_fd, leaf, &st, AT_SYMLINK_NOFOLLOW) != 0) {
        int err = errno;
        (void)close(parent_fd);
        return map_errno(err);
    }
    (void)close(parent_fd);
    if (S_ISDIR(st.st_mode)) return WUBU_OS_UNLINK_EDIR;
    if (S_ISLNK(st.st_mode)) return WUBU_OS_UNLINK_ESYMLINK;
    if (!S_ISREG(st.st_mode)) return WUBU_OS_UNLINK_ENOTREG;

    WuBuOSUnlinkOwnedEntry *by_path = find_owned_by_path(engine, abs);
    if (by_path) {
        return by_path->task_id == task_id
            ? WUBU_OS_UNLINK_EDUP : WUBU_OS_UNLINK_EOWNED;
    }
    WuBuOSUnlinkOwnedEntry *by_ino =
        find_owned_by_inode(engine, (uint64_t)st.st_dev, (uint64_t)st.st_ino);
    if (by_ino && by_ino->task_id != task_id) return WUBU_OS_UNLINK_EOWNED;

    WuBuOSUnlinkOwnedEntry *slot = NULL;
    for (uint32_t i = 0u; i < engine->owned_cap; i++) {
        if (!engine->owned[i].used) {
            slot = &engine->owned[i];
            break;
        }
    }
    if (!slot) return WUBU_OS_UNLINK_EBOUND;

    memset(slot, 0, sizeof(*slot));
    slot->used = true;
    slot->task_id = task_id;
    memcpy(slot->abs_path, abs, strlen(abs) + 1u);
    slot->dev = (uint64_t)st.st_dev;
    slot->ino = (uint64_t)st.st_ino;
    engine->owned_count++;
    return WUBU_OS_UNLINK_OK;
}

/* ==========================================================================
 * Public decisions, trace and telemetry
 * ========================================================================== */

int wubu_os_unlink_check(WuBuOSUnlinkEngine *engine, uint32_t task_id,
                         const char *path, WuBuOSUnlinkDecision *out)
{
    return evaluate(engine, task_id, path, false, out);
}

int wubu_os_unlink_execute(WuBuOSUnlinkEngine *engine, uint32_t task_id,
                           const char *path, WuBuOSUnlinkDecision *out)
{
    return evaluate(engine, task_id, path, true, out);
}

uint32_t wubu_os_unlink_trace_count(const WuBuOSUnlinkEngine *engine)
{
    return (engine && engine->ready) ? engine->trace_count : 0u;
}

const WuBuOSUnlinkDecision *
wubu_os_unlink_trace_get(const WuBuOSUnlinkEngine *engine, uint32_t index)
{
    if (!engine || !engine->ready || index >= engine->trace_count ||
        engine->trace_cap == 0u || !engine->trace)
        return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint64_t wubu_os_unlink_trace_digest(const WuBuOSUnlinkEngine *engine)
{
    return (engine && engine->ready) ? engine->chain_digest : 0u;
}

void wubu_os_unlink_stats(const WuBuOSUnlinkEngine *engine,
                          WuBuOSUnlinkStats *out)
{
    if (!out) return;
    if (!engine) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = engine->stats;
}

const char *wubu_os_unlink_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_UNLINK_REASON_ALLOW_OWNED:      return "allow_owned";
    case WUBU_OS_UNLINK_REASON_OUTSIDE_VIEW:     return "outside_view";
    case WUBU_OS_UNLINK_REASON_CROSS_TASK:       return "cross_task";
    case WUBU_OS_UNLINK_REASON_NOT_OWNED:        return "not_owned";
    case WUBU_OS_UNLINK_REASON_SYMLINK_ESCAPE:   return "symlink_escape";
    case WUBU_OS_UNLINK_REASON_DIRECTORY:        return "directory";
    case WUBU_OS_UNLINK_REASON_NOT_FOUND:        return "not_found";
    case WUBU_OS_UNLINK_REASON_NOT_REGULAR:      return "not_regular";
    case WUBU_OS_UNLINK_REASON_IDENTITY_CHANGED: return "identity_changed";
    case WUBU_OS_UNLINK_REASON_INVALID:          return "invalid";
    case WUBU_OS_UNLINK_REASON_UNKNOWN_TASK:     return "unknown_task";
    case WUBU_OS_UNLINK_REASON_IO_ERROR:         return "io_error";
    default:                                     return "unknown";
    }
}
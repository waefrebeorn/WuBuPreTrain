/*
 * wubu_os_rename.c -- Harness-mediated rename/replace policy for WuBuOS.
 *
 * See include/wubu_os_rename.h and docs/WUBUOS_RENAME.md.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "wubu_os_rename.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1u << 0)
#endif
#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE (1u << 1)
#endif

/* openat2(2) resolve flags (linux/openat2.h).  The argument block layout is
 * stable and passed by size, so a local copy keeps this translation unit
 * buildable on hosts whose libc headers predate the syscall. */
#ifndef RESOLVE_NO_MAGICLINKS
#define RESOLVE_NO_MAGICLINKS 0x02u
#endif
#ifndef RESOLVE_BENEATH
#define RESOLVE_BENEATH 0x08u
#endif

struct rename_open_how {
    uint64_t flags;
    uint64_t mode;
    uint64_t resolve;
};

#define RENAME_TRACE_MAGIC   0x57425552454E414Du /* "WBURENAM" */

typedef enum {
    RENAME_VIEW_NONE    = 0,
    RENAME_VIEW_INSIDE  = 1,
    RENAME_VIEW_OUTSIDE = 2
} RenameViewState;

/* ==========================================================================
 * Small deterministic helpers
 * ========================================================================== */

static uint64_t fnv64_update(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static bool copy_cstr(char *dst, size_t cap, const char *src)
{
    if (!dst || !src || cap == 0u) return false;
    size_t len = strlen(src);
    if (len == 0u || len >= cap) return false;
    memcpy(dst, src, len + 1u);
    return true;
}

static bool join_path(char *out, size_t cap, const char *parent,
                      const char *leaf)
{
    if (!out || !parent || !leaf) return false;
    size_t plen = strlen(parent);
    size_t llen = strlen(leaf);
    if (plen == 0u || llen == 0u) return false;
    bool need_slash = !(plen == 1u && parent[0] == '/');
    size_t total = plen + (need_slash ? 1u : 0u) + llen + 1u;
    if (total > cap) return false;
    memcpy(out, parent, plen);
    size_t pos = plen;
    if (need_slash) out[pos++] = '/';
    memcpy(out + pos, leaf, llen + 1u);
    return true;
}

static bool path_within(const char *root, const char *path)
{
    if (!root || !path) return false;
    size_t rlen = strlen(root);
    if (rlen == 0u || strcmp(root, "/") == 0) return false;
    if (strncmp(path, root, rlen) != 0) return false;
    return path[rlen] == '\0' || path[rlen] == '/';
}

/* ==========================================================================
 * Atomic namespace operations (never fall back to non-atomic rename)
 * ========================================================================== */

static int rename_at2(int src_fd, const char *src, int dst_fd,
                      const char *dst, unsigned int flags)
{
#if defined(SYS_renameat2)
    return (int)syscall(SYS_renameat2, src_fd, src, dst_fd, dst, flags);
#else
    (void)src_fd;
    (void)src;
    (void)dst_fd;
    (void)dst;
    (void)flags;
    errno = ENOSYS;
    return -1;
#endif
}

static void rename_sync_parent(const char *path)
{
    char parent[WUBU_OS_RENAME_PATH_MAX];
    const char *slash = strrchr(path, '/');
    if (!slash) return;
    size_t plen = (size_t)(slash - path);
    if (plen == 0u) {
        parent[0] = '/';
        parent[1] = '\0';
    } else {
        if (plen >= sizeof(parent)) return;
        memcpy(parent, path, plen);
        parent[plen] = '\0';
    }
    int fd = open(parent, O_RDONLY | O_DIRECTORY);
    if (fd < 0) return;
    (void)fsync(fd);
    (void)close(fd);
}

/* ==========================================================================
 * Identity and canonical path resolution
 * ========================================================================== */

static void identity_from_stat(WuBuOSRenameIdentity *id, const struct stat *st)
{
    memset(id, 0, sizeof(*id));
    id->present = true;
    id->dev = (uint64_t)st->st_dev;
    id->ino = (uint64_t)st->st_ino;
    id->mode = (uint32_t)st->st_mode;
    id->size = st->st_size > 0 ? (uint64_t)st->st_size : 0u;
    id->mtime_ns = (uint64_t)st->st_mtim.tv_sec * 1000000000ULL +
                   (uint64_t)st->st_mtim.tv_nsec;
    id->ctime_ns = (uint64_t)st->st_ctim.tv_sec * 1000000000ULL +
                   (uint64_t)st->st_ctim.tv_nsec;
}

static bool identity_matches(const WuBuOSRenameIdentity *id,
                             const struct stat *st)
{
    if (!id || !id->present) return false;
    uint64_t size = st->st_size > 0 ? (uint64_t)st->st_size : 0u;
    uint64_t mtime_ns = (uint64_t)st->st_mtim.tv_sec * 1000000000ULL +
                        (uint64_t)st->st_mtim.tv_nsec;
    uint64_t ctime_ns = (uint64_t)st->st_ctim.tv_sec * 1000000000ULL +
                        (uint64_t)st->st_ctim.tv_nsec;
    return id->dev == (uint64_t)st->st_dev &&
           id->ino == (uint64_t)st->st_ino &&
           id->mode == (uint32_t)st->st_mode &&
           id->size == size &&
           id->mtime_ns == mtime_ns &&
           id->ctime_ns == ctime_ns;
}

/* renameat2(RENAME_EXCHANGE) legitimately updates the moved inode's ctime,
 * so the post-swap check must compare the stable identity fields only. */
static bool identity_matches_swapped(const WuBuOSRenameIdentity *id,
                                     const struct stat *st)
{
    if (!id || !id->present) return false;
    uint64_t size = st->st_size > 0 ? (uint64_t)st->st_size : 0u;
    uint64_t mtime_ns = (uint64_t)st->st_mtim.tv_sec * 1000000000ULL +
                        (uint64_t)st->st_mtim.tv_nsec;
    return id->dev == (uint64_t)st->st_dev &&
           id->ino == (uint64_t)st->st_ino &&
           id->mode == (uint32_t)st->st_mode &&
           id->size == size &&
           id->mtime_ns == mtime_ns;
}

/*
 * Canonicalise the existing parent directory with realpath(), attach the
 * literal leaf and capture the leaf's identity with lstat() (never following
 * a symlink at the leaf).  The canonical parent's directory identity is
 * captured as well so the commit phase can prove it pinned the same
 * directory object.  A missing leaf is not an error; a missing parent is
 * ENOENT and an existing symlink leaf is ESYMLINK.
 */
static int rename_canonicalize(const char *path, char *out, size_t cap,
                               WuBuOSRenameIdentity *identity,
                               WuBuOSRenameIdentity *parent_identity)
{
    memset(identity, 0, sizeof(*identity));
    if (parent_identity) memset(parent_identity, 0, sizeof(*parent_identity));
    if (!path || path[0] != '/') return WUBU_OS_RENAME_EINVAL;
    size_t len = strlen(path);
    if (len < 2u || len >= cap) return WUBU_OS_RENAME_EINVAL;
    if (path[len - 1u] == '/') return WUBU_OS_RENAME_EINVAL;

    const char *slash = strrchr(path, '/');
    if (!slash) return WUBU_OS_RENAME_EINVAL;
    const char *leaf = slash + 1;
    if (leaf[0] == '\0' || strcmp(leaf, ".") == 0 || strcmp(leaf, "..") == 0) {
        return WUBU_OS_RENAME_EINVAL;
    }

    char parent[WUBU_OS_RENAME_PATH_MAX];
    size_t parent_len = (size_t)(slash - path);
    if (parent_len == 0u) {
        parent[0] = '/';
        parent[1] = '\0';
    } else {
        if (parent_len >= sizeof(parent)) return WUBU_OS_RENAME_EINVAL;
        memcpy(parent, path, parent_len);
        parent[parent_len] = '\0';
    }

    char parent_real[PATH_MAX];
    if (realpath(parent, parent_real) == NULL) {
        return errno == ENOENT ? WUBU_OS_RENAME_ENOENT : WUBU_OS_RENAME_EINVAL;
    }
    struct stat parent_st;
    if (stat(parent_real, &parent_st) != 0 || !S_ISDIR(parent_st.st_mode)) {
        return errno == ENOENT ? WUBU_OS_RENAME_ENOENT : WUBU_OS_RENAME_EINVAL;
    }
    if (parent_identity) identity_from_stat(parent_identity, &parent_st);
    if (!join_path(out, cap, parent_real, leaf)) return WUBU_OS_RENAME_EINVAL;

    struct stat st;
    if (lstat(out, &st) == 0) {
        identity_from_stat(identity, &st);
        if (S_ISLNK(st.st_mode)) return WUBU_OS_RENAME_ESYMLINK;
    } else if (errno != ENOENT) {
        return WUBU_OS_RENAME_EINVAL;
    }
    return WUBU_OS_RENAME_OK;
}

/* ==========================================================================
 * Config and engine lifecycle
 * ========================================================================== */

void wubu_os_rename_default_cfg(WuBuOSRenameCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_roots = 64u;
    cfg->max_owners = 1024u;
    cfg->trace_capacity = 1024u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
}

int wubu_os_rename_validate_cfg(const WuBuOSRenameCfg *cfg)
{
    if (!cfg) return WUBU_OS_RENAME_EINVAL;
    if (cfg->max_roots < 1u || cfg->max_owners < 1u ||
        cfg->trace_capacity < 1u) {
        return WUBU_OS_RENAME_EBOUND;
    }
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_RENAME_PATH_MAX)) {
        return WUBU_OS_RENAME_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_RENAME_EINVAL;
    }
    return WUBU_OS_RENAME_OK;
}

int wubu_os_rename_init(WuBuOSRenameEngine *engine,
                        const WuBuOSRenameCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_RENAME_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;

    int rc = wubu_os_rename_validate_cfg(cfg);
    if (rc != WUBU_OS_RENAME_OK) return rc;
    engine->cfg = *cfg;

    engine->roots = (WuBuOSRenameRoot *)calloc(cfg->max_roots,
                                               sizeof(*engine->roots));
    engine->owners = (WuBuOSRenameOwner *)calloc(cfg->max_owners,
                                                 sizeof(*engine->owners));
    engine->trace = (WuBuOSRenameDecision *)calloc(cfg->trace_capacity,
                                                   sizeof(*engine->trace));
    if (!engine->roots || !engine->owners || !engine->trace) {
        wubu_os_rename_destroy(engine);
        return WUBU_OS_RENAME_EBOUND;
    }
    engine->root_capacity = cfg->max_roots;
    engine->owner_capacity = cfg->max_owners;
    engine->trace_cap = cfg->trace_capacity;

    if (cfg->journal_enabled && cfg->journal_path[0] != '\0') {
        engine->journal_fd = open(cfg->journal_path,
                                  O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (engine->journal_fd < 0) {
            wubu_os_rename_destroy(engine);
            return WUBU_OS_RENAME_EJOURNAL;
        }
    }

    engine->chain_digest = 1469598103934665603ULL;
    engine->stats.chain_digest = engine->chain_digest;
    engine->ready = true;
    return WUBU_OS_RENAME_OK;
}

void wubu_os_rename_destroy(WuBuOSRenameEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        (void)close(engine->journal_fd);
    }
    free(engine->roots);
    free(engine->owners);
    free(engine->trace);
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
}

/* ==========================================================================
 * Allowed views and task ownership
 * ========================================================================== */

static RenameViewState rename_view_state(const WuBuOSRenameEngine *engine,
                                         const char *task_id,
                                         const char *path)
{
    bool has_view = false;
    for (uint32_t i = 0; i < engine->root_count; i++) {
        if (strcmp(engine->roots[i].task_id, task_id) != 0) continue;
        has_view = true;
        if (path_within(engine->roots[i].root, path)) {
            return RENAME_VIEW_INSIDE;
        }
    }
    return has_view ? RENAME_VIEW_OUTSIDE : RENAME_VIEW_NONE;
}

/* Return the registered view root that contains `path` for `task_id`. */
static const WuBuOSRenameRoot *
rename_view_root_find(const WuBuOSRenameEngine *engine, const char *task_id,
                      const char *path)
{
    for (uint32_t i = 0; i < engine->root_count; i++) {
        if (strcmp(engine->roots[i].task_id, task_id) != 0) continue;
        if (path_within(engine->roots[i].root, path)) {
            return &engine->roots[i];
        }
    }
    return NULL;
}

int wubu_os_rename_add_view(WuBuOSRenameEngine *engine,
                            const char *task_id, const char *root)
{
    if (!engine || !engine->ready || !task_id || !root) {
        return WUBU_OS_RENAME_EINVAL;
    }
    size_t tlen = strlen(task_id);
    if (tlen == 0u || tlen >= WUBU_OS_RENAME_TASK_MAX) {
        return WUBU_OS_RENAME_EINVAL;
    }
    char root_real[PATH_MAX];
    if (realpath(root, root_real) == NULL) {
        return WUBU_OS_RENAME_EVIEW;
    }
    if (strcmp(root_real, "/") == 0) return WUBU_OS_RENAME_EVIEW;
    if (strlen(root_real) >= WUBU_OS_RENAME_PATH_MAX) {
        return WUBU_OS_RENAME_EBOUND;
    }
    struct stat st;
    if (stat(root_real, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return WUBU_OS_RENAME_EVIEW;
    }

    for (uint32_t i = 0; i < engine->root_count; i++) {
        if (strcmp(engine->roots[i].task_id, task_id) == 0 &&
            strcmp(engine->roots[i].root, root_real) == 0) {
            return WUBU_OS_RENAME_OK;
        }
    }
    if (engine->root_count >= engine->root_capacity) {
        return WUBU_OS_RENAME_EBOUND;
    }
    WuBuOSRenameRoot *slot = &engine->roots[engine->root_count++];
    memset(slot, 0, sizeof(*slot));
    (void)copy_cstr(slot->task_id, sizeof(slot->task_id), task_id);
    (void)copy_cstr(slot->root, sizeof(slot->root), root_real);
    slot->dev = (uint64_t)st.st_dev;
    slot->ino = (uint64_t)st.st_ino;
    return WUBU_OS_RENAME_OK;
}

static int rename_owner_find(const WuBuOSRenameEngine *engine,
                             const char *path)
{
    for (uint32_t i = 0; i < engine->owner_count; i++) {
        if (strcmp(engine->owners[i].path, path) == 0) return (int)i;
    }
    return -1;
}

static void rename_owner_remove(WuBuOSRenameEngine *engine, const char *path)
{
    int idx = rename_owner_find(engine, path);
    if (idx < 0) return;
    uint32_t last = engine->owner_count - 1u;
    if ((uint32_t)idx != last) {
        engine->owners[idx] = engine->owners[last];
    }
    engine->owner_count--;
}

static int rename_owner_set(WuBuOSRenameEngine *engine, const char *task_id,
                            const char *path, uint64_t dev, uint64_t ino)
{
    int idx = rename_owner_find(engine, path);
    if (idx >= 0) {
        WuBuOSRenameOwner *owner = &engine->owners[idx];
        (void)copy_cstr(owner->task_id, sizeof(owner->task_id), task_id);
        owner->dev = dev;
        owner->ino = ino;
        owner->registered_seq = engine->seq;
        return WUBU_OS_RENAME_OK;
    }
    if (engine->owner_count >= engine->owner_capacity) {
        return WUBU_OS_RENAME_EBOUND;
    }
    WuBuOSRenameOwner *owner = &engine->owners[engine->owner_count++];
    memset(owner, 0, sizeof(*owner));
    (void)copy_cstr(owner->task_id, sizeof(owner->task_id), task_id);
    (void)copy_cstr(owner->path, sizeof(owner->path), path);
    owner->dev = dev;
    owner->ino = ino;
    owner->registered_seq = engine->seq;
    return WUBU_OS_RENAME_OK;
}

int wubu_os_rename_register_owner(WuBuOSRenameEngine *engine,
                                  const char *task_id, const char *path)
{
    if (!engine || !engine->ready || !task_id || !path) {
        return WUBU_OS_RENAME_EINVAL;
    }
    size_t tlen = strlen(task_id);
    if (tlen == 0u || tlen >= WUBU_OS_RENAME_TASK_MAX) {
        return WUBU_OS_RENAME_EINVAL;
    }

    char canon[WUBU_OS_RENAME_PATH_MAX];
    WuBuOSRenameIdentity identity;
    int rc = rename_canonicalize(path, canon, sizeof(canon), &identity, NULL);
    if (rc == WUBU_OS_RENAME_ESYMLINK) return WUBU_OS_RENAME_ESYMLINK;
    if (rc != WUBU_OS_RENAME_OK) {
        return rc == WUBU_OS_RENAME_ENOENT ? WUBU_OS_RENAME_EVIEW
                                           : WUBU_OS_RENAME_EINVAL;
    }
    if (rename_view_state(engine, task_id, canon) != RENAME_VIEW_INSIDE) {
        return WUBU_OS_RENAME_EVIEW;
    }

    int idx = rename_owner_find(engine, canon);
    if (idx >= 0 && strcmp(engine->owners[idx].task_id, task_id) != 0) {
        return WUBU_OS_RENAME_EFOREIGN;
    }
    return rename_owner_set(engine, task_id, canon,
                            identity.present ? identity.dev : 0u,
                            identity.present ? identity.ino : 0u);
}

/* ==========================================================================
 * Deterministic decision trace, chain digest and NDJSON journal
 * ========================================================================== */

static uint64_t rename_chain_step(uint64_t chain,
                                  const WuBuOSRenameDecision *d)
{
    uint64_t head[4];
    head[0] = d->seq;
    head[1] = ((uint64_t)d->stage << 32) | (uint64_t)d->verdict;
    head[2] = (uint64_t)d->reason;
    head[3] = (uint64_t)(d->dst_present ? 1u : 0u) |
              ((uint64_t)(d->replaced ? 1u : 0u) << 8);
    chain = fnv64_update(chain, head, sizeof(head));
    chain = fnv64_update(chain, d->task_id, strlen(d->task_id));
    chain = fnv64_update(chain, d->src, strlen(d->src));
    chain = fnv64_update(chain, d->dst, strlen(d->dst));
    return chain;
}

static bool json_escape_into(const char *in, char *out, size_t cap)
{
    size_t pos = 0u;
    for (const unsigned char *p = (const unsigned char *)in; *p; p++) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') {
            if (pos + 2u >= cap) return false;
            out[pos++] = '\\';
            out[pos++] = (char)c;
        } else if (c < 0x20u) {
            static const char hex[] = "0123456789abcdef";
            if (pos + 6u >= cap) return false;
            out[pos++] = '\\';
            out[pos++] = 'u';
            out[pos++] = '0';
            out[pos++] = '0';
            out[pos++] = hex[(c >> 4) & 0x0fu];
            out[pos++] = hex[c & 0x0fu];
        } else {
            if (pos + 1u >= cap) return false;
            out[pos++] = (char)c;
        }
    }
    if (pos >= cap) return false;
    out[pos] = '\0';
    return true;
}

static char *rename_format_record(const WuBuOSRenameDecision *d)
{
    const char *stage = wubu_os_rename_stage_name(d->stage);
    const char *verdict = d->verdict == WUBU_OS_RENAME_VERDICT_ALLOW
                              ? "allow" : "deny";
    const char *reason = wubu_os_rename_reason_name(d->reason);

    size_t tlen = strlen(d->task_id);
    size_t slen = strlen(d->src);
    size_t dlen = strlen(d->dst);
    size_t et_cap = 6u * tlen + 8u;
    size_t es_cap = 6u * slen + 8u;
    size_t ed_cap = 6u * dlen + 8u;
    size_t line_cap = et_cap + es_cap + ed_cap + 512u;

    char *etask = (char *)malloc(et_cap);
    char *esrc = (char *)malloc(es_cap);
    char *edst = (char *)malloc(ed_cap);
    char *line = (char *)malloc(line_cap);
    if (!etask || !esrc || !edst || !line ||
        !json_escape_into(d->task_id, etask, et_cap) ||
        !json_escape_into(d->src, esrc, es_cap) ||
        !json_escape_into(d->dst, edst, ed_cap)) {
        free(etask);
        free(esrc);
        free(edst);
        free(line);
        return NULL;
    }

    int n = snprintf(line, line_cap,
                     "{\"schema\":\"wubu_rename_trace\",\"seq\":%llu,"
                     "\"stage\":\"%s\",\"verdict\":\"%s\",\"reason\":\"%s\","
                     "\"task\":\"%s\",\"src\":\"%s\",\"dst\":\"%s\","
                     "\"dst_present\":%s,\"replaced\":%s,"
                     "\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq, stage, verdict, reason,
                     etask, esrc, edst,
                     d->dst_present ? "true" : "false",
                     d->replaced ? "true" : "false",
                     (unsigned long long)d->chain);
    free(etask);
    free(esrc);
    free(edst);
    if (n < 0 || (size_t)n >= line_cap) {
        free(line);
        return NULL;
    }
    return line;
}

static int write_all_fd(int fd, const char *buf, size_t len)
{
    const char *p = buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static void rename_journal_write(WuBuOSRenameEngine *engine,
                                 const WuBuOSRenameDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) return;
    char *line = rename_format_record(d);
    if (!line) {
        engine->stats.journal_write_failures++;
        return;
    }
    int rc = write_all_fd(engine->journal_fd, line, strlen(line));
    if (rc == 0 && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) rc = -1;
    }
    if (rc != 0) engine->stats.journal_write_failures++;
    free(line);
}

static void rename_trace_push(WuBuOSRenameEngine *engine,
                              WuBuOSRenameDecision *d)
{
    d->seq = engine->seq++;
    engine->chain_digest = rename_chain_step(engine->chain_digest, d);
    d->chain = engine->chain_digest;
    engine->stats.chain_digest = engine->chain_digest;

    if (engine->trace_cap > 0u && engine->trace) {
        if (engine->trace_count < engine->trace_cap) {
            uint32_t pos = (engine->trace_head + engine->trace_count) %
                           engine->trace_cap;
            engine->trace[pos] = *d;
            engine->trace_count++;
        } else {
            engine->trace[engine->trace_head] = *d;
            engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
            engine->stats.trace_dropped++;
        }
    }
    engine->stats.trace_records++;
    rename_journal_write(engine, d);
}

static int rename_finalize(WuBuOSRenameEngine *engine,
                           WuBuOSRenameDecision *d,
                           uint32_t verdict, uint32_t reason, int status,
                           WuBuOSRenameDecision *out)
{
    d->verdict = verdict;
    d->reason = reason;
    if (verdict == WUBU_OS_RENAME_VERDICT_ALLOW) {
        engine->stats.allowed++;
        if (reason == WUBU_OS_RENAME_REASON_VIEW_ESCAPE_SOURCE ||
            reason == WUBU_OS_RENAME_REASON_VIEW_ESCAPE_DEST) {
            engine->stats.escaping_rename_accept_count++;
        }
        if (reason == WUBU_OS_RENAME_REASON_FOREIGN_SOURCE_OWNER ||
            reason == WUBU_OS_RENAME_REASON_FOREIGN_DEST_OWNER) {
            engine->stats.foreign_replace_accept_count++;
        }
        if (reason == WUBU_OS_RENAME_REASON_IDENTITY_CHANGED ||
            reason == WUBU_OS_RENAME_REASON_DEST_APPEARED) {
            engine->stats.replaced_destination_accept_count++;
        }
    } else {
        engine->stats.denied++;
    }
    rename_trace_push(engine, d);
    if (out) *out = *d;
    return status;
}

/* ==========================================================================
 * Ticket binding
 * ========================================================================== */

static uint64_t rename_identity_hash(uint64_t hash,
                                     const WuBuOSRenameIdentity *id)
{
    uint64_t fields[7];
    fields[0] = id->present ? 1u : 0u;
    fields[1] = id->dev;
    fields[2] = id->ino;
    fields[3] = id->mode;
    fields[4] = id->size;
    fields[5] = id->mtime_ns;
    fields[6] = id->ctime_ns;
    return fnv64_update(hash, fields, sizeof(fields));
}

static uint64_t rename_ticket_token(const WuBuOSRenameTicket *t)
{
    uint64_t hash = RENAME_TRACE_MAGIC ^ 1469598103934665603ULL;
    hash = fnv64_update(hash, t->task_id, strlen(t->task_id));
    hash = fnv64_update(hash, t->src, strlen(t->src));
    hash = fnv64_update(hash, t->dst, strlen(t->dst));
    hash = rename_identity_hash(hash, &t->src_identity);
    hash = rename_identity_hash(hash, &t->dst_identity);
    hash = rename_identity_hash(hash, &t->src_parent_identity);
    hash = rename_identity_hash(hash, &t->dst_parent_identity);
    uint64_t meta[3];
    meta[0] = t->replace_requested ? 1u : 0u;
    meta[1] = t->check_seq;
    meta[2] = t->check_chain;
    hash = fnv64_update(hash, meta, sizeof(meta));
    return hash;
}

static bool rename_ticket_ok(const WuBuOSRenameTicket *t)
{
    return rename_ticket_token(t) == t->token;
}

/* ==========================================================================
 * Commit-time parent pinning (closes the ancestor-swap TOCTOU)
 * ========================================================================== */

/*
 * Split a canonical absolute path into its parent directory and literal leaf.
 * rename_canonicalize() already rejected trailing slashes and "." / ".."
 * leaves, so the last path component is always a plain name.
 */
static bool rename_split_parent(const char *path, char *parent, size_t cap,
                                const char **leaf_out)
{
    if (!path || path[0] != '/' || !parent || cap == 0u) return false;
    const char *slash = strrchr(path, '/');
    if (!slash || slash[1] == '\0') return false;
    size_t plen = (size_t)(slash - path);
    if (plen == 0u) {
        if (cap < 2u) return false;
        parent[0] = '/';
        parent[1] = '\0';
    } else {
        if (plen >= cap) return false;
        memcpy(parent, path, plen);
        parent[plen] = '\0';
    }
    *leaf_out = slash + 1;
    return true;
}

/*
 * Open `parent` beneath the registered view root as a pinned directory
 * descriptor.  The root is opened by path and its captured identity is
 * checked, then openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS) resolves the
 * relative parent path inside that root, so a symlinked ancestor that leaves
 * the view is rejected with EXDEV.  The pinned directory's identity must
 * match the directory observed at check time; any swap or move fails closed.
 */
static int rename_open_pinned_parent(const WuBuOSRenameRoot *root,
                                     const char *parent,
                                     const WuBuOSRenameIdentity *expect,
                                     int *out_fd)
{
    *out_fd = -1;
    if (!root || !parent || !expect) return WUBU_OS_RENAME_EINVAL;
    size_t rlen = strlen(root->root);
    if (rlen == 0u || strncmp(parent, root->root, rlen) != 0) {
        return WUBU_OS_RENAME_EVIEW;
    }
    if (parent[rlen] != '\0' && parent[rlen] != '/') {
        return WUBU_OS_RENAME_EVIEW;
    }
    const char *rel = parent + rlen;
    while (*rel == '/') rel++;
    if (*rel == '\0') rel = ".";

    int root_fd = open(root->root, O_PATH | O_DIRECTORY | O_CLOEXEC);
    if (root_fd < 0) return WUBU_OS_RENAME_EVIEW;
    struct stat root_st;
    if (fstat(root_fd, &root_st) != 0 || !S_ISDIR(root_st.st_mode) ||
        (uint64_t)root_st.st_dev != root->dev ||
        (uint64_t)root_st.st_ino != root->ino) {
        (void)close(root_fd);
        return WUBU_OS_RENAME_EVIEW;
    }

#ifdef SYS_openat2
    struct rename_open_how how;
    memset(&how, 0, sizeof(how));
    how.flags = (uint64_t)(O_PATH | O_DIRECTORY | O_CLOEXEC);
    how.resolve = (uint64_t)(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS);
    int fd = (int)syscall(SYS_openat2, root_fd, rel, &how, sizeof(how));
#else
    int fd = -1;
    errno = ENOSYS;
#endif
    int saved = errno;
    (void)close(root_fd);
    if (fd < 0) {
        if (saved == ENOSYS || saved == EINVAL) return WUBU_OS_RENAME_ENOSYS;
        if (saved == EXDEV || saved == ELOOP) return WUBU_OS_RENAME_EVIEW;
        if (saved == ENOENT || saved == ENOTDIR) return WUBU_OS_RENAME_ENOENT;
        return WUBU_OS_RENAME_EIO;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
        (void)close(fd);
        return WUBU_OS_RENAME_EIO;
    }
    if (expect->present &&
        ((uint64_t)st.st_dev != expect->dev ||
         (uint64_t)st.st_ino != expect->ino)) {
        (void)close(fd);
        return WUBU_OS_RENAME_EIDENTITY;
    }
    *out_fd = fd;
    return WUBU_OS_RENAME_OK;
}

static uint32_t rename_pin_reason(int pin, bool source_side)
{
    if (pin == WUBU_OS_RENAME_EIDENTITY) {
        return WUBU_OS_RENAME_REASON_IDENTITY_CHANGED;
    }
    if (pin == WUBU_OS_RENAME_ENOSYS) {
        return WUBU_OS_RENAME_REASON_ATOMIC_UNSUPPORTED;
    }
    if (pin == WUBU_OS_RENAME_EVIEW) {
        return source_side ? WUBU_OS_RENAME_REASON_VIEW_ESCAPE_SOURCE
                           : WUBU_OS_RENAME_REASON_VIEW_ESCAPE_DEST;
    }
    if (pin == WUBU_OS_RENAME_ENOENT) {
        return source_side ? WUBU_OS_RENAME_REASON_SOURCE_MISSING
                           : WUBU_OS_RENAME_REASON_DEST_MISSING;
    }
    return WUBU_OS_RENAME_REASON_INVALID;
}

/* ==========================================================================
 * Check / commit mediation
 * ========================================================================== */

int wubu_os_rename_check(WuBuOSRenameEngine *engine,
                         const WuBuOSRenameRequest *request,
                         WuBuOSRenameTicket *out_ticket,
                         WuBuOSRenameDecision *out_decision)
{
    if (!engine || !engine->ready || !request) return WUBU_OS_RENAME_EINVAL;
    if (out_ticket) memset(out_ticket, 0, sizeof(*out_ticket));
    engine->stats.checks++;

    WuBuOSRenameDecision d;
    memset(&d, 0, sizeof(d));
    d.stage = WUBU_OS_RENAME_STAGE_CHECK;

    if (!memchr(request->task_id, '\0', sizeof(request->task_id)) ||
        !memchr(request->src, '\0', sizeof(request->src)) ||
        !memchr(request->dst, '\0', sizeof(request->dst)) ||
        !copy_cstr(d.task_id, sizeof(d.task_id), request->task_id) ||
        !copy_cstr(d.src, sizeof(d.src), request->src) ||
        !copy_cstr(d.dst, sizeof(d.dst), request->dst)) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EINVAL, out_decision);
    }
    if (request->flags & ~WUBU_OS_RENAME_F_REPLACE) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EINVAL, out_decision);
    }

    char src_canon[WUBU_OS_RENAME_PATH_MAX];
    char dst_canon[WUBU_OS_RENAME_PATH_MAX];
    WuBuOSRenameIdentity src_id;
    WuBuOSRenameIdentity dst_id;
    WuBuOSRenameIdentity src_parent_id;
    WuBuOSRenameIdentity dst_parent_id;

    int rc = rename_canonicalize(request->src, src_canon, sizeof(src_canon),
                                 &src_id, &src_parent_id);
    if (rc == WUBU_OS_RENAME_OK) {
        (void)copy_cstr(d.src, sizeof(d.src), src_canon);
    } else if (rc == WUBU_OS_RENAME_ESYMLINK) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_SYMLINK,
                               WUBU_OS_RENAME_ESYMLINK, out_decision);
    } else if (rc == WUBU_OS_RENAME_ENOENT) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_SOURCE_MISSING,
                               WUBU_OS_RENAME_ENOENT, out_decision);
    } else {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EINVAL, out_decision);
    }

    rc = rename_canonicalize(request->dst, dst_canon, sizeof(dst_canon),
                             &dst_id, &dst_parent_id);
    if (rc == WUBU_OS_RENAME_OK) {
        (void)copy_cstr(d.dst, sizeof(d.dst), dst_canon);
    } else if (rc == WUBU_OS_RENAME_ESYMLINK) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_SYMLINK,
                               WUBU_OS_RENAME_ESYMLINK, out_decision);
    } else {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EINVAL, out_decision);
    }

    if (!src_id.present) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_SOURCE_MISSING,
                               WUBU_OS_RENAME_ENOENT, out_decision);
    }
    if (!S_ISREG(src_id.mode)) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EINVAL, out_decision);
    }
    if (dst_id.present && !S_ISREG(dst_id.mode)) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EINVAL, out_decision);
    }

    RenameViewState view = rename_view_state(engine, request->task_id,
                                             src_canon);
    if (view == RENAME_VIEW_NONE) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_VIEW_UNKNOWN,
                               WUBU_OS_RENAME_EVIEW, out_decision);
    }
    if (view == RENAME_VIEW_OUTSIDE) {
        engine->stats.escaping_rename_attempts++;
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_VIEW_ESCAPE_SOURCE,
                               WUBU_OS_RENAME_EVIEW, out_decision);
    }

    view = rename_view_state(engine, request->task_id, dst_canon);
    if (view == RENAME_VIEW_NONE) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_VIEW_UNKNOWN,
                               WUBU_OS_RENAME_EVIEW, out_decision);
    }
    if (view == RENAME_VIEW_OUTSIDE) {
        engine->stats.escaping_rename_attempts++;
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_VIEW_ESCAPE_DEST,
                               WUBU_OS_RENAME_EVIEW, out_decision);
    }

    int src_owner = rename_owner_find(engine, src_canon);
    if (src_owner < 0) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_UNOWNED_SOURCE,
                               WUBU_OS_RENAME_EFOREIGN, out_decision);
    }
    if (strcmp(engine->owners[src_owner].task_id, request->task_id) != 0) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_FOREIGN_SOURCE_OWNER,
                               WUBU_OS_RENAME_EFOREIGN, out_decision);
    }
    if (engine->owners[src_owner].dev != 0u &&
        (engine->owners[src_owner].dev != src_id.dev ||
         engine->owners[src_owner].ino != src_id.ino)) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_SOURCE_CHANGED,
                               WUBU_OS_RENAME_EIDENTITY, out_decision);
    }
    if (engine->owners[src_owner].dev == 0u) {
        engine->owners[src_owner].dev = src_id.dev;
        engine->owners[src_owner].ino = src_id.ino;
    }

    int dst_owner = rename_owner_find(engine, dst_canon);
    if (dst_id.present) {
        if (dst_owner < 0) {
            engine->stats.foreign_replace_attempts++;
            return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                                   WUBU_OS_RENAME_REASON_UNOWNED_DEST,
                                   WUBU_OS_RENAME_EFOREIGN, out_decision);
        }
        if (strcmp(engine->owners[dst_owner].task_id, request->task_id) != 0) {
            engine->stats.foreign_replace_attempts++;
            return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                                   WUBU_OS_RENAME_REASON_FOREIGN_DEST_OWNER,
                                   WUBU_OS_RENAME_EFOREIGN, out_decision);
        }
        if (!(request->flags & WUBU_OS_RENAME_F_REPLACE)) {
            return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                                   WUBU_OS_RENAME_REASON_DEST_EXISTS,
                                   WUBU_OS_RENAME_EEXIST, out_decision);
        }
        if (engine->owners[dst_owner].dev != 0u &&
            (engine->owners[dst_owner].dev != dst_id.dev ||
             engine->owners[dst_owner].ino != dst_id.ino)) {
            engine->stats.replaced_destination_attempts++;
            return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                                   WUBU_OS_RENAME_REASON_IDENTITY_CHANGED,
                                   WUBU_OS_RENAME_EIDENTITY, out_decision);
        }
        if (engine->owners[dst_owner].dev == 0u) {
            engine->owners[dst_owner].dev = dst_id.dev;
            engine->owners[dst_owner].ino = dst_id.ino;
        }
    } else if (dst_owner >= 0) {
        rename_owner_remove(engine, dst_canon);
    }

    d.dst_present = dst_id.present;
    d.replaced = dst_id.present &&
                 (request->flags & WUBU_OS_RENAME_F_REPLACE) != 0u;
    uint32_t reason = dst_id.present
                          ? WUBU_OS_RENAME_REASON_ALLOW_REPLACE_OWN
                          : WUBU_OS_RENAME_REASON_ALLOW_NEW;

    if (out_ticket) {
        memset(out_ticket, 0, sizeof(*out_ticket));
        out_ticket->valid = true;
        out_ticket->replace_requested =
            (request->flags & WUBU_OS_RENAME_F_REPLACE) != 0u;
        (void)copy_cstr(out_ticket->task_id, sizeof(out_ticket->task_id),
                        request->task_id);
        (void)copy_cstr(out_ticket->src, sizeof(out_ticket->src), src_canon);
        (void)copy_cstr(out_ticket->dst, sizeof(out_ticket->dst), dst_canon);
        out_ticket->src_identity = src_id;
        out_ticket->dst_identity = dst_id;
        out_ticket->src_parent_identity = src_parent_id;
        out_ticket->dst_parent_identity = dst_parent_id;
    }

    int status = rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_ALLOW,
                                 reason, WUBU_OS_RENAME_OK, out_decision);
    if (out_ticket) {
        out_ticket->check_seq = d.seq;
        out_ticket->check_chain = engine->chain_digest;
        out_ticket->token = rename_ticket_token(out_ticket);
    }
    return status;
}

static int rename_commit_pinned(WuBuOSRenameEngine *engine,
                                WuBuOSRenameTicket *ticket,
                                int src_fd, int dst_fd,
                                const char *src_leaf, const char *dst_leaf,
                                WuBuOSRenameDecision *d,
                                WuBuOSRenameDecision *out_decision)
{
    struct stat src_st;
    if (fstatat(src_fd, src_leaf, &src_st, AT_SYMLINK_NOFOLLOW) != 0) {
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_SOURCE_MISSING,
                               WUBU_OS_RENAME_ENOENT, out_decision);
    }
    if (S_ISLNK(src_st.st_mode)) {
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_SYMLINK,
                               WUBU_OS_RENAME_ESYMLINK, out_decision);
    }
    if (!S_ISREG(src_st.st_mode)) {
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EINVAL, out_decision);
    }
    if (!identity_matches(&ticket->src_identity, &src_st)) {
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_SOURCE_CHANGED,
                               WUBU_OS_RENAME_EIDENTITY, out_decision);
    }

    struct stat dst_st;
    bool dst_now = fstatat(dst_fd, dst_leaf, &dst_st, AT_SYMLINK_NOFOLLOW) == 0;
    if (dst_now) {
        if (S_ISLNK(dst_st.st_mode)) {
            return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                                   WUBU_OS_RENAME_REASON_SYMLINK,
                                   WUBU_OS_RENAME_ESYMLINK, out_decision);
        }
        if (!S_ISREG(dst_st.st_mode)) {
            return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                                   WUBU_OS_RENAME_REASON_INVALID,
                                   WUBU_OS_RENAME_EINVAL, out_decision);
        }
    }

    if (!ticket->dst_identity.present) {
        if (dst_now) {
            engine->stats.replaced_destination_attempts++;
            return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                                   WUBU_OS_RENAME_REASON_DEST_APPEARED,
                                   WUBU_OS_RENAME_EIDENTITY, out_decision);
        }
        int rc = rename_at2(src_fd, src_leaf, dst_fd, dst_leaf,
                            RENAME_NOREPLACE);
        if (rc != 0) {
            int err = errno;
            if (err == EEXIST) {
                engine->stats.replaced_destination_attempts++;
                return rename_finalize(engine, d,
                                       WUBU_OS_RENAME_VERDICT_DENY,
                                       WUBU_OS_RENAME_REASON_DEST_APPEARED,
                                       WUBU_OS_RENAME_EIDENTITY, out_decision);
            }
            if (err == ENOSYS || err == EINVAL || err == EOPNOTSUPP) {
                return rename_finalize(engine, d,
                                       WUBU_OS_RENAME_VERDICT_DENY,
                                       WUBU_OS_RENAME_REASON_ATOMIC_UNSUPPORTED,
                                       WUBU_OS_RENAME_ENOSYS, out_decision);
            }
            return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                                   WUBU_OS_RENAME_REASON_INVALID,
                                   WUBU_OS_RENAME_EIO, out_decision);
        }
        rename_owner_remove(engine, ticket->src);
        (void)rename_owner_set(engine, ticket->task_id, ticket->dst,
                               (uint64_t)src_st.st_dev,
                               (uint64_t)src_st.st_ino);
        if (engine->cfg.sync_on_write) {
            rename_sync_parent(ticket->dst);
            rename_sync_parent(ticket->src);
        }
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_ALLOW,
                               WUBU_OS_RENAME_REASON_ALLOW_NEW,
                               WUBU_OS_RENAME_OK, out_decision);
    }

    if (!ticket->replace_requested) {
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_DEST_EXISTS,
                               WUBU_OS_RENAME_EEXIST, out_decision);
    }
    if (!dst_now) {
        engine->stats.replaced_destination_attempts++;
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_DEST_MISSING,
                               WUBU_OS_RENAME_EIDENTITY, out_decision);
    }
    if (!identity_matches(&ticket->dst_identity, &dst_st)) {
        engine->stats.replaced_destination_attempts++;
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_IDENTITY_CHANGED,
                               WUBU_OS_RENAME_EIDENTITY, out_decision);
    }

    int dst_owner = rename_owner_find(engine, ticket->dst);
    if (dst_owner < 0) {
        engine->stats.foreign_replace_attempts++;
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_UNOWNED_DEST,
                               WUBU_OS_RENAME_EFOREIGN, out_decision);
    }
    if (strcmp(engine->owners[dst_owner].task_id, ticket->task_id) != 0) {
        engine->stats.foreign_replace_attempts++;
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_FOREIGN_DEST_OWNER,
                               WUBU_OS_RENAME_EFOREIGN, out_decision);
    }

    int rc = rename_at2(src_fd, src_leaf, dst_fd, dst_leaf, RENAME_EXCHANGE);
    if (rc != 0) {
        int err = errno;
        if (err == ENOENT) {
            engine->stats.replaced_destination_attempts++;
            return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                                   WUBU_OS_RENAME_REASON_DEST_MISSING,
                                   WUBU_OS_RENAME_EIDENTITY, out_decision);
        }
        if (err == ENOSYS || err == EINVAL || err == EOPNOTSUPP) {
            return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                                   WUBU_OS_RENAME_REASON_ATOMIC_UNSUPPORTED,
                                   WUBU_OS_RENAME_ENOSYS, out_decision);
        }
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EIO, out_decision);
    }

    /* After the exchange, the displaced destination is at src_leaf. */
    struct stat swapped;
    bool swapped_match = (fstatat(src_fd, src_leaf, &swapped,
                                  AT_SYMLINK_NOFOLLOW) == 0) &&
                         identity_matches_swapped(&ticket->dst_identity, &swapped);
    if (!swapped_match) {
        (void)rename_at2(src_fd, src_leaf, dst_fd, dst_leaf, RENAME_EXCHANGE);
        engine->stats.replaced_destination_attempts++;
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_IDENTITY_CHANGED,
                               WUBU_OS_RENAME_EIDENTITY, out_decision);
    }
    if (unlinkat(src_fd, src_leaf, 0) != 0) {
        (void)rename_at2(src_fd, src_leaf, dst_fd, dst_leaf, RENAME_EXCHANGE);
        return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EIO, out_decision);
    }

    rename_owner_remove(engine, ticket->src);
    (void)rename_owner_set(engine, ticket->task_id, ticket->dst,
                           (uint64_t)src_st.st_dev,
                           (uint64_t)src_st.st_ino);
    engine->stats.own_replaces++;
    if (engine->cfg.sync_on_write) {
        rename_sync_parent(ticket->dst);
        rename_sync_parent(ticket->src);
    }
    d->dst_present = true;
    d->replaced = true;
    return rename_finalize(engine, d, WUBU_OS_RENAME_VERDICT_ALLOW,
                           WUBU_OS_RENAME_REASON_ALLOW_REPLACE_OWN,
                           WUBU_OS_RENAME_OK, out_decision);
}

int wubu_os_rename_commit(WuBuOSRenameEngine *engine,
                          WuBuOSRenameTicket *ticket,
                          WuBuOSRenameDecision *out_decision)
{
    if (!engine || !engine->ready) return WUBU_OS_RENAME_EINVAL;
    engine->stats.commits++;

    WuBuOSRenameDecision d;
    memset(&d, 0, sizeof(d));
    d.stage = WUBU_OS_RENAME_STAGE_COMMIT;
    if (!ticket || !ticket->valid) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EINVAL, out_decision);
    }
    (void)copy_cstr(d.task_id, sizeof(d.task_id), ticket->task_id);
    (void)copy_cstr(d.src, sizeof(d.src), ticket->src);
    (void)copy_cstr(d.dst, sizeof(d.dst), ticket->dst);
    d.dst_present = ticket->dst_identity.present;
    d.replaced = ticket->dst_identity.present && ticket->replace_requested;

    if (!rename_ticket_ok(ticket)) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_ETICKET, out_decision);
    }

    const WuBuOSRenameRoot *src_root =
        rename_view_root_find(engine, ticket->task_id, ticket->src);
    if (!src_root) {
        engine->stats.view_recheck_denies++;
        engine->stats.escaping_rename_attempts++;
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_VIEW_ESCAPE_SOURCE,
                               WUBU_OS_RENAME_EVIEW, out_decision);
    }
    const WuBuOSRenameRoot *dst_root =
        rename_view_root_find(engine, ticket->task_id, ticket->dst);
    if (!dst_root) {
        engine->stats.view_recheck_denies++;
        engine->stats.escaping_rename_attempts++;
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_VIEW_ESCAPE_DEST,
                               WUBU_OS_RENAME_EVIEW, out_decision);
    }

    char src_parent[WUBU_OS_RENAME_PATH_MAX];
    char dst_parent[WUBU_OS_RENAME_PATH_MAX];
    const char *src_leaf = NULL;
    const char *dst_leaf = NULL;
    if (!rename_split_parent(ticket->src, src_parent, sizeof(src_parent),
                             &src_leaf) ||
        !rename_split_parent(ticket->dst, dst_parent, sizeof(dst_parent),
                             &dst_leaf)) {
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               WUBU_OS_RENAME_REASON_INVALID,
                               WUBU_OS_RENAME_EINVAL, out_decision);
    }

    int src_fd = -1;
    int dst_fd = -1;
    int pin = rename_open_pinned_parent(src_root, src_parent,
                                        &ticket->src_parent_identity, &src_fd);
    if (pin != WUBU_OS_RENAME_OK) {
        engine->stats.path_pin_failures++;
        if (pin == WUBU_OS_RENAME_EVIEW) {
            engine->stats.escaping_rename_attempts++;
        }
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               rename_pin_reason(pin, true), pin,
                               out_decision);
    }
    pin = rename_open_pinned_parent(dst_root, dst_parent,
                                    &ticket->dst_parent_identity, &dst_fd);
    if (pin != WUBU_OS_RENAME_OK) {
        (void)close(src_fd);
        engine->stats.path_pin_failures++;
        if (pin == WUBU_OS_RENAME_EVIEW) {
            engine->stats.escaping_rename_attempts++;
        }
        return rename_finalize(engine, &d, WUBU_OS_RENAME_VERDICT_DENY,
                               rename_pin_reason(pin, false), pin,
                               out_decision);
    }
    engine->stats.path_pin_successes++;

    int status = rename_commit_pinned(engine, ticket, src_fd, dst_fd,
                                      src_leaf, dst_leaf, &d, out_decision);
    (void)close(src_fd);
    (void)close(dst_fd);
    return status;
}

int wubu_os_rename_apply(WuBuOSRenameEngine *engine,
                         const WuBuOSRenameRequest *request,
                         WuBuOSRenameDecision *out_decision)
{
    WuBuOSRenameTicket ticket;
    WuBuOSRenameDecision check_decision;
    int rc = wubu_os_rename_check(engine, request, &ticket, &check_decision);
    if (rc != WUBU_OS_RENAME_OK) {
        if (out_decision) *out_decision = check_decision;
        return rc;
    }
    return wubu_os_rename_commit(engine, &ticket, out_decision);
}

/* ==========================================================================
 * Introspection and trace export
 * ========================================================================== */

const WuBuOSRenameDecision *
wubu_os_rename_trace_get(const WuBuOSRenameEngine *engine, uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_rename_trace_count(const WuBuOSRenameEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

uint64_t wubu_os_rename_trace_digest(const WuBuOSRenameEngine *engine)
{
    if (!engine) return 0u;
    return engine->chain_digest;
}

void wubu_os_rename_stats(const WuBuOSRenameEngine *engine,
                          WuBuOSRenameStats *out)
{
    if (!out) return;
    if (!engine) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = engine->stats;
}

int wubu_os_rename_trace_export_jsonl(const WuBuOSRenameEngine *engine,
                                       const char *path)
{
    if (!engine || !path || path[0] == '\0') return WUBU_OS_RENAME_EINVAL;
    FILE *fp = fopen(path, "wb");
    if (!fp) return WUBU_OS_RENAME_EJOURNAL;
    int rc = WUBU_OS_RENAME_OK;
    for (uint32_t i = 0; i < wubu_os_rename_trace_count(engine); i++) {
        const WuBuOSRenameDecision *d = wubu_os_rename_trace_get(engine, i);
        if (!d) continue;
        char *line = rename_format_record(d);
        if (!line) {
            rc = WUBU_OS_RENAME_EJOURNAL;
            break;
        }
        if (fputs(line, fp) == EOF) rc = WUBU_OS_RENAME_EJOURNAL;
        free(line);
        if (rc != WUBU_OS_RENAME_OK) break;
    }
    if (fclose(fp) != 0 && rc == WUBU_OS_RENAME_OK) {
        rc = WUBU_OS_RENAME_EJOURNAL;
    }
    return rc;
}

int wubu_os_rename_status_json(FILE *f, const WuBuOSRenameEngine *engine)
{
    if (!f) return WUBU_OS_RENAME_EINVAL;
    if (!engine) {
        fprintf(f, "{\"schema\":\"wubu.os_rename_status/1\","
                   "\"ready\":false}\n");
        return WUBU_OS_RENAME_OK;
    }
    const WuBuOSRenameStats *s = &engine->stats;
    fprintf(f,
            "{\"schema\":\"wubu.os_rename_status/1\","
            "\"ready\":%s,\"roots\":%u,\"owners\":%u,"
            "\"checks\":%llu,\"commits\":%llu,\"allowed\":%llu,"
            "\"denied\":%llu,\"own_replaces\":%llu,"
            "\"escaping_rename_attempts\":%llu,"
            "\"escaping_rename_accept_count\":%llu,"
            "\"foreign_replace_attempts\":%llu,"
            "\"foreign_replace_accept_count\":%llu,"
            "\"replaced_destination_attempts\":%llu,"
            "\"replaced_destination_accept_count\":%llu,"
            "\"trace_records\":%llu,\"trace_dropped\":%llu,"
            "\"journal_write_failures\":%llu,"
            "\"view_recheck_denies\":%llu,"
            "\"path_pin_successes\":%llu,"
            "\"path_pin_failures\":%llu,"
            "\"chain_digest\":\"%016llx\"}\n",
            engine->ready ? "true" : "false",
            engine->root_count, engine->owner_count,
            (unsigned long long)s->checks,
            (unsigned long long)s->commits,
            (unsigned long long)s->allowed,
            (unsigned long long)s->denied,
            (unsigned long long)s->own_replaces,
            (unsigned long long)s->escaping_rename_attempts,
            (unsigned long long)s->escaping_rename_accept_count,
            (unsigned long long)s->foreign_replace_attempts,
            (unsigned long long)s->foreign_replace_accept_count,
            (unsigned long long)s->replaced_destination_attempts,
            (unsigned long long)s->replaced_destination_accept_count,
            (unsigned long long)s->trace_records,
            (unsigned long long)s->trace_dropped,
            (unsigned long long)s->journal_write_failures,
            (unsigned long long)s->view_recheck_denies,
            (unsigned long long)s->path_pin_successes,
            (unsigned long long)s->path_pin_failures,
            (unsigned long long)engine->chain_digest);
    return WUBU_OS_RENAME_OK;
}

const char *wubu_os_rename_reason_name(uint32_t reason)
{
    switch (reason) {
    case WUBU_OS_RENAME_REASON_ALLOW_NEW: return "allow_new";
    case WUBU_OS_RENAME_REASON_ALLOW_REPLACE_OWN: return "allow_replace_own";
    case WUBU_OS_RENAME_REASON_VIEW_ESCAPE_SOURCE: return "view_escape_source";
    case WUBU_OS_RENAME_REASON_VIEW_ESCAPE_DEST: return "view_escape_dest";
    case WUBU_OS_RENAME_REASON_FOREIGN_SOURCE_OWNER: return "foreign_source_owner";
    case WUBU_OS_RENAME_REASON_FOREIGN_DEST_OWNER: return "foreign_dest_owner";
    case WUBU_OS_RENAME_REASON_UNOWNED_SOURCE: return "unowned_source";
    case WUBU_OS_RENAME_REASON_UNOWNED_DEST: return "unowned_dest";
    case WUBU_OS_RENAME_REASON_DEST_EXISTS: return "dest_exists";
    case WUBU_OS_RENAME_REASON_IDENTITY_CHANGED: return "identity_changed";
    case WUBU_OS_RENAME_REASON_DEST_APPEARED: return "dest_appeared";
    case WUBU_OS_RENAME_REASON_DEST_MISSING: return "dest_missing";
    case WUBU_OS_RENAME_REASON_SOURCE_MISSING: return "source_missing";
    case WUBU_OS_RENAME_REASON_SOURCE_CHANGED: return "source_changed";
    case WUBU_OS_RENAME_REASON_SYMLINK: return "symlink";
    case WUBU_OS_RENAME_REASON_INVALID: return "invalid";
    case WUBU_OS_RENAME_REASON_VIEW_UNKNOWN: return "view_unknown";
    case WUBU_OS_RENAME_REASON_ATOMIC_UNSUPPORTED: return "atomic_unsupported";
    default: return "unknown";
    }
}

const char *wubu_os_rename_stage_name(uint32_t stage)
{
    switch (stage) {
    case WUBU_OS_RENAME_STAGE_CHECK: return "check";
    case WUBU_OS_RENAME_STAGE_COMMIT: return "commit";
    default: return "unknown";
    }
}

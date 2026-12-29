/*
 * wubu_os_rmdir.c -- Harness-mediated directory removal policy for WuBuOS.
 *
 * See include/wubu_os_rmdir.h and docs/WUBUOS_RMDIR.md.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_rmdir.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define RMDIR_DEFAULT_OWNED_DIRS 64u
#define RMDIR_DEFAULT_TRACE      256u

/* ------------------------------------------------------------------------- */
/* Small helpers                                                             */
/* ------------------------------------------------------------------------- */

static int rmdir_copy_str(char *dst, size_t cap, const char *src)
{
    if (!dst || !src || cap == 0u) return -1;
    size_t n = strlen(src);
    if (n >= cap) return -1;
    memcpy(dst, src, n + 1u);
    return 0;
}

static int rmdir_write_all(int fd, const void *buf, size_t len)
{
    const unsigned char *p = (const unsigned char *)buf;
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

static int rmdir_errno_to_status(int err)
{
    switch (err) {
    case ENOENT:             return WUBU_OS_RMDIR_ENOENT;
    case ENOTDIR:            return WUBU_OS_RMDIR_ENOTDIR;
    case ELOOP:              return WUBU_OS_RMDIR_ESYMLINK;
    case ENOTEMPTY:
    case EEXIST:             return WUBU_OS_RMDIR_ENONEMPTY;
    case ENAMETOOLONG:       return WUBU_OS_RMDIR_EBOUND;
    default:                 return WUBU_OS_RMDIR_EIO;
    }
}

static uint8_t rmdir_status_to_reason(int status)
{
    switch (status) {
    case WUBU_OS_RMDIR_EOUTSIDE:  return WUBU_OS_RMDIR_REASON_OUTSIDE_VIEW;
    case WUBU_OS_RMDIR_ECROSS:    return WUBU_OS_RMDIR_REASON_CROSS_TASK;
    case WUBU_OS_RMDIR_ENOTOWNED: return WUBU_OS_RMDIR_REASON_NOT_OWNED;
    case WUBU_OS_RMDIR_ENONEMPTY: return WUBU_OS_RMDIR_REASON_NONEMPTY;
    case WUBU_OS_RMDIR_ENOENT:    return WUBU_OS_RMDIR_REASON_NOT_FOUND;
    case WUBU_OS_RMDIR_ENOTDIR:   return WUBU_OS_RMDIR_REASON_NOT_DIRECTORY;
    case WUBU_OS_RMDIR_ESYMLINK:  return WUBU_OS_RMDIR_REASON_SYMLINK;
    case WUBU_OS_RMDIR_EBOUND:    return WUBU_OS_RMDIR_REASON_BOUND;
    case WUBU_OS_RMDIR_EINVAL:    return WUBU_OS_RMDIR_REASON_INVALID;
    case WUBU_OS_RMDIR_EIO:       return WUBU_OS_RMDIR_REASON_IO;
    case WUBU_OS_RMDIR_EIDENTITY: return WUBU_OS_RMDIR_REASON_IDENTITY_CHANGED;
    default:                      return WUBU_OS_RMDIR_REASON_INVALID;
    }
}

/* FNV-1a over canonical decision fields.  Non-cryptographic, deterministic
 * chain suitable for trace ordering/tamper-evident training data. */
static uint64_t rmdir_hash_update(uint64_t h, const void *data, size_t len)
{
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0u; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t rmdir_hash_u64(uint64_t h, uint64_t v)
{
    unsigned char b[8];
    for (unsigned i = 0u; i < 8u; i++) {
        b[i] = (unsigned char)((v >> (i * 8u)) & 0xffu);
    }
    return rmdir_hash_update(h, b, sizeof(b));
}

/* Normalise a path relative to the allowed view.  Rejects "." / ".." escape
 * components and rejects the view root itself. */
static int rmdir_normalize_rel(const char *rel_in, char *rel_out, size_t cap)
{
    if (!rel_in || rel_in[0] == '\0') return WUBU_OS_RMDIR_EINVAL;
    size_t out_len = 0u;
    const char *p = rel_in;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != '/') p++;
        size_t len = (size_t)(p - start);
        if (len == 1u && start[0] == '.') continue;
        if (len == 2u && start[0] == '.' && start[1] == '.') {
            return WUBU_OS_RMDIR_EOUTSIDE;
        }
        if (out_len > 0u) {
            if (out_len + 1u >= cap) return WUBU_OS_RMDIR_EBOUND;
            rel_out[out_len++] = '/';
        }
        if (out_len + len >= cap) return WUBU_OS_RMDIR_EBOUND;
        memcpy(rel_out + out_len, start, len);
        out_len += len;
    }
    if (out_len == 0u) return WUBU_OS_RMDIR_EOUTSIDE;
    rel_out[out_len] = '\0';
    return WUBU_OS_RMDIR_OK;
}

static int rmdir_path_to_rel(const WuBuOSRmdirContext *ctx, const char *path,
                             char *rel_out, size_t cap)
{
    if (!path || path[0] == '\0') return WUBU_OS_RMDIR_EINVAL;
    const char *rel = path;
    if (path[0] == '/') {
        size_t vlen = strlen(ctx->view_real);
        if (strncmp(path, ctx->view_real, vlen) != 0) {
            return WUBU_OS_RMDIR_EOUTSIDE;
        }
        if (path[vlen] != '/') return WUBU_OS_RMDIR_EOUTSIDE;
        rel = path + vlen + 1u;
    }
    return rmdir_normalize_rel(rel, rel_out, cap);
}

static int rmdir_join_abs(const WuBuOSRmdirContext *ctx, const char *rel,
                          char *out, size_t cap)
{
    size_t vlen = strlen(ctx->view_real);
    size_t rlen = strlen(rel);
    if (vlen + 1u + rlen >= cap) return WUBU_OS_RMDIR_EBOUND;
    memcpy(out, ctx->view_real, vlen);
    out[vlen] = '/';
    memcpy(out + vlen + 1u, rel, rlen + 1u);
    return WUBU_OS_RMDIR_OK;
}

/*
 * Walk every intermediate component from the view-root descriptor with
 * O_NOFOLLOW.  Returns an open descriptor for the parent directory, the final
 * component name and its lstat result (never following symlinks).
 */
static int rmdir_open_parent(const WuBuOSRmdirContext *ctx, const char *rel,
                             int *out_parent, char *out_name, size_t name_cap,
                             struct stat *out_st)
{
    int cur = dup(ctx->view_fd);
    if (cur < 0) return WUBU_OS_RMDIR_EIO;

    const char *p = rel;
    for (;;) {
        const char *slash = strchr(p, '/');
        if (!slash) break;
        size_t len = (size_t)(slash - p);
        if (len == 0u || len >= NAME_MAX + 1u) {
            close(cur);
            return (len == 0u) ? WUBU_OS_RMDIR_EINVAL : WUBU_OS_RMDIR_EBOUND;
        }
        char comp[NAME_MAX + 1u];
        memcpy(comp, p, len);
        comp[len] = '\0';
        int next = openat(cur, comp,
                          O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        int saved = errno;
        close(cur);
        if (next < 0) return rmdir_errno_to_status(saved);
        cur = next;
        p = slash + 1;
    }

    size_t nlen = strlen(p);
    if (nlen == 0u) {
        close(cur);
        return WUBU_OS_RMDIR_EINVAL;
    }
    if (nlen >= name_cap) {
        close(cur);
        return WUBU_OS_RMDIR_EBOUND;
    }
    memcpy(out_name, p, nlen + 1u);
    if (fstatat(cur, out_name, out_st, AT_SYMLINK_NOFOLLOW) != 0) {
        int saved = errno;
        close(cur);
        return rmdir_errno_to_status(saved);
    }
    *out_parent = cur;
    return WUBU_OS_RMDIR_OK;
}

static int rmdir_check_empty(int parent_fd, const char *name, bool *out_empty)
{
    *out_empty = false;
    int fd = openat(parent_fd, name,
                    O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return rmdir_errno_to_status(errno);
    DIR *d = fdopendir(fd);
    if (!d) {
        int saved = errno;
        close(fd);
        return rmdir_errno_to_status(saved);
    }
    bool empty = true;
    int saved = 0;
    for (;;) {
        errno = 0;
        struct dirent *ent = readdir(d);
        if (!ent) {
            saved = errno;
            break;
        }
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        empty = false;
        break;
    }
    closedir(d);
    if (!empty) return WUBU_OS_RMDIR_OK;
    if (saved != 0) return rmdir_errno_to_status(saved);
    *out_empty = true;
    return WUBU_OS_RMDIR_OK;
}

/* ------------------------------------------------------------------------- */
/* Config / lifecycle                                                        */
/* ------------------------------------------------------------------------- */

void wubu_os_rmdir_default_cfg(WuBuOSRmdirConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_owned_dirs = RMDIR_DEFAULT_OWNED_DIRS;
    cfg->max_trace_records = RMDIR_DEFAULT_TRACE;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
}

int wubu_os_rmdir_validate_cfg(const WuBuOSRmdirConfig *cfg)
{
    if (!cfg) return WUBU_OS_RMDIR_EINVAL;
    if (cfg->view_root[0] == '\0') return WUBU_OS_RMDIR_EINVAL;
    if (cfg->view_root[0] != '/') return WUBU_OS_RMDIR_EINVAL;
    if (cfg->max_owned_dirs == 0u) return WUBU_OS_RMDIR_EINVAL;
    if (cfg->max_trace_records == 0u) return WUBU_OS_RMDIR_EINVAL;
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_RMDIR_EINVAL;
    }
    return WUBU_OS_RMDIR_OK;
}

int wubu_os_rmdir_init(WuBuOSRmdirContext *ctx, const WuBuOSRmdirConfig *cfg)
{
    if (!ctx || !cfg) return WUBU_OS_RMDIR_EINVAL;
    memset(ctx, 0, sizeof(*ctx));
    ctx->view_fd = -1;
    ctx->journal_fd = -1;

    int rc = wubu_os_rmdir_validate_cfg(cfg);
    if (rc != WUBU_OS_RMDIR_OK) return rc;

    char *resolved = realpath(cfg->view_root, NULL);
    if (!resolved) {
        return rmdir_errno_to_status(errno);
    }
    int copy_rc = rmdir_copy_str(ctx->view_real, sizeof(ctx->view_real),
                                 resolved);
    free(resolved);
    if (copy_rc != 0) {
        return WUBU_OS_RMDIR_EBOUND;
    }

    int fd = open(ctx->view_real, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return rmdir_errno_to_status(errno);

    ctx->owned = (WuBuOSRmdirOwnedDir *)calloc(cfg->max_owned_dirs,
                                               sizeof(*ctx->owned));
    ctx->trace = (WuBuOSRmdirDecision *)calloc(cfg->max_trace_records,
                                               sizeof(*ctx->trace));
    if (!ctx->owned || !ctx->trace) {
        free(ctx->owned);
        free(ctx->trace);
        close(fd);
        ctx->owned = NULL;
        ctx->trace = NULL;
        return WUBU_OS_RMDIR_EIO;
    }

    ctx->cfg = *cfg;
    ctx->view_fd = fd;
    ctx->trace_cap = cfg->max_trace_records;
    ctx->chain_digest = 1469598103934665603ULL;

    if (cfg->journal_enabled) {
        int jfd = open(cfg->journal_path,
                       O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
        if (jfd < 0) {
            free(ctx->owned);
            free(ctx->trace);
            close(fd);
            ctx->owned = NULL;
            ctx->trace = NULL;
            ctx->view_fd = -1;
            return WUBU_OS_RMDIR_EIO;
        }
        ctx->journal_fd = jfd;
    }

    ctx->ready = true;
    return WUBU_OS_RMDIR_OK;
}

void wubu_os_rmdir_destroy(WuBuOSRmdirContext *ctx)
{
    if (!ctx) return;
    if (ctx->journal_fd >= 0) close(ctx->journal_fd);
    if (ctx->view_fd >= 0) close(ctx->view_fd);
    free(ctx->owned);
    free(ctx->trace);
    memset(ctx, 0, sizeof(*ctx));
    ctx->view_fd = -1;
    ctx->journal_fd = -1;
}

/* ------------------------------------------------------------------------- */
/* Ownership registry                                                        */
/* ------------------------------------------------------------------------- */

static int rmdir_find_owned(const WuBuOSRmdirContext *ctx, const char *abs,
                            uint32_t *out_index)
{
    for (uint32_t i = 0u; i < ctx->owned_count; i++) {
        if (strcmp(ctx->owned[i].path, abs) == 0) {
            if (out_index) *out_index = i;
            return WUBU_OS_RMDIR_OK;
        }
    }
    return WUBU_OS_RMDIR_ENOENT;
}

static int rmdir_find_owned_by_inode(const WuBuOSRmdirContext *ctx,
                                     uint64_t dev, uint64_t ino,
                                     uint32_t *out_index)
{
    for (uint32_t i = 0u; i < ctx->owned_count; i++) {
        if (ctx->owned[i].dev == dev && ctx->owned[i].ino == ino) {
            if (out_index) *out_index = i;
            return WUBU_OS_RMDIR_OK;
        }
    }
    return WUBU_OS_RMDIR_ENOENT;
}

static void rmdir_remove_owned(WuBuOSRmdirContext *ctx, uint32_t index)
{
    if (index >= ctx->owned_count) return;
    for (uint32_t i = index; i + 1u < ctx->owned_count; i++) {
        ctx->owned[i] = ctx->owned[i + 1u];
    }
    ctx->owned_count--;
}

int wubu_os_rmdir_register(WuBuOSRmdirContext *ctx, const char *task_id,
                           const char *path)
{
    if (!ctx || !ctx->ready) return WUBU_OS_RMDIR_EINVAL;
    if (!task_id || task_id[0] == '\0') return WUBU_OS_RMDIR_EINVAL;
    if (strlen(task_id) >= WUBU_OS_RMDIR_TASK_MAX) return WUBU_OS_RMDIR_EBOUND;

    char rel[WUBU_OS_RMDIR_PATH_MAX];
    int rc = rmdir_path_to_rel(ctx, path, rel, sizeof(rel));
    if (rc != WUBU_OS_RMDIR_OK) return rc;

    char abs[WUBU_OS_RMDIR_PATH_MAX];
    rc = rmdir_join_abs(ctx, rel, abs, sizeof(abs));
    if (rc != WUBU_OS_RMDIR_OK) return rc;

    int parent = -1;
    char name[NAME_MAX + 1u];
    struct stat st;
    rc = rmdir_open_parent(ctx, rel, &parent, name, sizeof(name), &st);
    if (rc != WUBU_OS_RMDIR_OK) return rc;
    close(parent);

    if (S_ISLNK(st.st_mode)) return WUBU_OS_RMDIR_ESYMLINK;
    if (!S_ISDIR(st.st_mode)) return WUBU_OS_RMDIR_ENOTDIR;

    uint32_t idx = 0u;
    if (rmdir_find_owned(ctx, abs, &idx) == WUBU_OS_RMDIR_OK) {
        if (strcmp(ctx->owned[idx].task_id, task_id) != 0) {
            return WUBU_OS_RMDIR_ECROSS;
        }
        if (ctx->owned[idx].dev != (uint64_t)st.st_dev ||
            ctx->owned[idx].ino != (uint64_t)st.st_ino) {
            return WUBU_OS_RMDIR_EIDENTITY;
        }
        return WUBU_OS_RMDIR_OK;
    }
    if (rmdir_find_owned_by_inode(ctx, (uint64_t)st.st_dev,
                                  (uint64_t)st.st_ino, &idx) ==
        WUBU_OS_RMDIR_OK) {
        if (strcmp(ctx->owned[idx].task_id, task_id) != 0) {
            return WUBU_OS_RMDIR_ECROSS;
        }
        return WUBU_OS_RMDIR_OK;
    }
    if (ctx->owned_count >= ctx->cfg.max_owned_dirs) {
        return WUBU_OS_RMDIR_EBOUND;
    }

    WuBuOSRmdirOwnedDir *e = &ctx->owned[ctx->owned_count++];
    memset(e, 0, sizeof(*e));
    e->dev = (uint64_t)st.st_dev;
    e->ino = (uint64_t)st.st_ino;
    if (rmdir_copy_str(e->task_id, sizeof(e->task_id), task_id) != 0 ||
        rmdir_copy_str(e->path, sizeof(e->path), abs) != 0) {
        ctx->owned_count--;
        return WUBU_OS_RMDIR_EBOUND;
    }
    return WUBU_OS_RMDIR_OK;
}

/* ------------------------------------------------------------------------- */
/* Decision trace                                                            */
/* ------------------------------------------------------------------------- */

static uint64_t rmdir_chain_append(uint64_t chain, const WuBuOSRmdirDecision *d)
{
    uint64_t h = chain;
    h = rmdir_hash_u64(h, d->seq);
    h = rmdir_hash_update(h, d->task_id, strlen(d->task_id));
    h = rmdir_hash_update(h, "\0", 1u);
    h = rmdir_hash_update(h, d->path, strlen(d->path));
    h = rmdir_hash_update(h, "\0", 1u);
    h = rmdir_hash_update(h, &d->verdict, 1u);
    h = rmdir_hash_update(h, &d->reason, 1u);
    uint64_t err = (uint64_t)(uint32_t)d->error;
    h = rmdir_hash_u64(h, err);
    return h;
}

static void rmdir_json_escape(FILE *fp, const char *s)
{
    if (!s) s = "";
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", fp); break;
        case '\\': fputs("\\\\", fp); break;
        case '\b': fputs("\\b", fp);  break;
        case '\f': fputs("\\f", fp);  break;
        case '\n': fputs("\\n", fp);  break;
        case '\r': fputs("\\r", fp);  break;
        case '\t': fputs("\\t", fp);  break;
        default:
            if (*p < 0x20u) {
                fprintf(fp, "\\u%04x", (unsigned)*p);
            } else {
                fputc((int)*p, fp);
            }
            break;
        }
    }
}

static void rmdir_emit_json(FILE *fp, const WuBuOSRmdirDecision *d)
{
    fputs("{\"schema\":\"wubu_wizard_trace\",\"kind\":\"fs_rmdir\"", fp);
    fprintf(fp, ",\"seq\":%llu", (unsigned long long)d->seq);
    fputs(",\"task\":\"", fp);
    rmdir_json_escape(fp, d->task_id);
    fputs("\",\"path\":\"", fp);
    rmdir_json_escape(fp, d->path);
    fputs("\",\"verdict\":\"", fp);
    rmdir_json_escape(fp, wubu_os_rmdir_verdict_name(d->verdict));
    fputs("\",\"reason\":\"", fp);
    rmdir_json_escape(fp, wubu_os_rmdir_reason_name(d->reason));
    fprintf(fp, "\",\"error\":%d,\"digest\":%llu}\n",
            (int)d->error, (unsigned long long)d->digest);
}

static void rmdir_journal_write(WuBuOSRmdirContext *ctx,
                                const WuBuOSRmdirDecision *d)
{
    if (ctx->journal_fd < 0) return;
    char *buf = NULL;
    size_t len = 0u;
    FILE *mem = open_memstream(&buf, &len);
    if (!mem) {
        ctx->stats.journal_write_failures++;
        return;
    }
    rmdir_emit_json(mem, d);
    if (fclose(mem) != 0) {
        free(buf);
        ctx->stats.journal_write_failures++;
        return;
    }
    int rc = rmdir_write_all(ctx->journal_fd, buf, len);
    if (rc == 0 && ctx->cfg.sync_on_write) {
        rc = fsync(ctx->journal_fd);
    }
    free(buf);
    if (rc != 0) {
        ctx->stats.journal_write_failures++;
        return;
    }
    ctx->stats.journal_records++;
}

static WuBuOSRmdirDecision *rmdir_append_decision(
        WuBuOSRmdirContext *ctx, const char *task_id, const char *path,
        uint8_t verdict, uint8_t reason, int32_t error)
{
    ctx->seq++;
    WuBuOSRmdirDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = ctx->seq;
    (void)rmdir_copy_str(d.task_id, sizeof(d.task_id), task_id ? task_id : "");
    (void)rmdir_copy_str(d.path, sizeof(d.path), path ? path : "");
    d.verdict = verdict;
    d.reason = reason;
    d.error = error;
    ctx->chain_digest = rmdir_chain_append(ctx->chain_digest, &d);
    d.digest = ctx->chain_digest;

    if (ctx->trace_count < ctx->trace_cap) {
        ctx->trace[ctx->trace_count++] = d;
    } else {
        memmove(&ctx->trace[0], &ctx->trace[1],
                (size_t)(ctx->trace_cap - 1u) * sizeof(ctx->trace[0]));
        ctx->trace[ctx->trace_cap - 1u] = d;
        ctx->stats.trace_dropped++;
    }
    ctx->stats.trace_records++;

    rmdir_journal_write(ctx, &d);
    if (ctx->trace_count > 0u) {
        return &ctx->trace[ctx->trace_count - 1u];
    }
    return NULL;
}

/* ------------------------------------------------------------------------- */
/* Removal policy                                                            */
/* ------------------------------------------------------------------------- */

static int rmdir_finish_deny(WuBuOSRmdirContext *ctx, const char *task_id,
                             const char *path, int status,
                             bool probe_outside, bool probe_cross,
                             bool probe_nonempty, WuBuOSRmdirDecision *out)
{
    WuBuOSRmdirDecision *d = rmdir_append_decision(
        ctx, task_id, path, WUBU_OS_RMDIR_VERDICT_DENY,
        rmdir_status_to_reason(status), status);
    if (out && d) *out = *d;
    ctx->stats.denied++;
    if (probe_outside) ctx->stats.outside_attempts++;
    if (probe_cross) ctx->stats.cross_task_attempts++;
    if (probe_nonempty) ctx->stats.nonempty_attempts++;
    return status;
}

static int rmdir_resolve_owned(const WuBuOSRmdirContext *ctx,
                               const char *abs, const struct stat *st,
                               const char *task_id, uint32_t *out_index)
{
    uint32_t idx = 0u;
    if (rmdir_find_owned(ctx, abs, &idx) == WUBU_OS_RMDIR_OK) {
        if (strcmp(ctx->owned[idx].task_id, task_id) != 0) {
            return WUBU_OS_RMDIR_ECROSS;
        }
        if (ctx->owned[idx].dev != (uint64_t)st->st_dev ||
            ctx->owned[idx].ino != (uint64_t)st->st_ino) {
            return WUBU_OS_RMDIR_EIDENTITY;
        }
        *out_index = idx;
        return WUBU_OS_RMDIR_OK;
    }
    if (rmdir_find_owned_by_inode(ctx, (uint64_t)st->st_dev,
                                  (uint64_t)st->st_ino, &idx) ==
        WUBU_OS_RMDIR_OK) {
        if (strcmp(ctx->owned[idx].task_id, task_id) != 0) {
            return WUBU_OS_RMDIR_ECROSS;
        }
        *out_index = idx;
        return WUBU_OS_RMDIR_OK;
    }
    return WUBU_OS_RMDIR_ENOTOWNED;
}

int wubu_os_rmdir_remove(WuBuOSRmdirContext *ctx, const char *task_id,
                         const char *path, WuBuOSRmdirDecision *out)
{
    if (out) memset(out, 0, sizeof(*out));
    if (!ctx || !ctx->ready) return WUBU_OS_RMDIR_EINVAL;
    ctx->stats.checks++;
    if (!task_id || task_id[0] == '\0') {
        return rmdir_finish_deny(ctx, task_id, path, WUBU_OS_RMDIR_EINVAL,
                                 false, false, false, out);
    }

    bool probe_outside = false;
    bool probe_cross = false;
    bool probe_nonempty = false;

    char rel[WUBU_OS_RMDIR_PATH_MAX];
    int rc = rmdir_path_to_rel(ctx, path, rel, sizeof(rel));
    if (rc != WUBU_OS_RMDIR_OK) {
        if (rc == WUBU_OS_RMDIR_EOUTSIDE) probe_outside = true;
        return rmdir_finish_deny(ctx, task_id, path, rc,
                                 probe_outside, false, false, out);
    }

    char abs[WUBU_OS_RMDIR_PATH_MAX];
    rc = rmdir_join_abs(ctx, rel, abs, sizeof(abs));
    if (rc != WUBU_OS_RMDIR_OK) {
        return rmdir_finish_deny(ctx, task_id, path, rc,
                                 false, false, false, out);
    }

    int parent = -1;
    char name[NAME_MAX + 1u];
    struct stat st;
    rc = rmdir_open_parent(ctx, rel, &parent, name, sizeof(name), &st);
    if (rc != WUBU_OS_RMDIR_OK) {
        return rmdir_finish_deny(ctx, task_id, path, rc,
                                 false, false, false, out);
    }

    if (S_ISLNK(st.st_mode)) {
        close(parent);
        return rmdir_finish_deny(ctx, task_id, path, WUBU_OS_RMDIR_ESYMLINK,
                                 false, false, false, out);
    }
    if (!S_ISDIR(st.st_mode)) {
        close(parent);
        return rmdir_finish_deny(ctx, task_id, path, WUBU_OS_RMDIR_ENOTDIR,
                                 false, false, false, out);
    }

    uint32_t owned_idx = 0u;
    rc = rmdir_resolve_owned(ctx, abs, &st, task_id, &owned_idx);
    if (rc != WUBU_OS_RMDIR_OK) {
        probe_cross = (rc == WUBU_OS_RMDIR_ECROSS);
        close(parent);
        return rmdir_finish_deny(ctx, task_id, path, rc,
                                 false, probe_cross, false, out);
    }

    bool empty = false;
    rc = rmdir_check_empty(parent, name, &empty);
    if (rc != WUBU_OS_RMDIR_OK) {
        close(parent);
        return rmdir_finish_deny(ctx, task_id, path, rc,
                                 false, false, false, out);
    }
    if (!empty) {
        probe_nonempty = true;
        close(parent);
        return rmdir_finish_deny(ctx, task_id, path,
                                 WUBU_OS_RMDIR_ENONEMPTY,
                                 false, false, probe_nonempty, out);
    }

    /* Kernel re-checks emptiness and refuses non-directories atomically. */
    if (unlinkat(parent, name, AT_REMOVEDIR) != 0) {
        int saved = errno;
        close(parent);
        int status = rmdir_errno_to_status(saved);
        if (status == WUBU_OS_RMDIR_ENONEMPTY) probe_nonempty = true;
        return rmdir_finish_deny(ctx, task_id, path, status,
                                 false, false, probe_nonempty, out);
    }
    close(parent);

    rmdir_remove_owned(ctx, owned_idx);
    ctx->stats.owned_removed++;

    WuBuOSRmdirDecision *d = rmdir_append_decision(
        ctx, task_id, path, WUBU_OS_RMDIR_VERDICT_ALLOW,
        WUBU_OS_RMDIR_REASON_ALLOWED, WUBU_OS_RMDIR_OK);
    if (out && d) *out = *d;
    ctx->stats.allowed++;
    return WUBU_OS_RMDIR_OK;
}

/* ------------------------------------------------------------------------- */
/* Trace / stats accessors                                                   */
/* ------------------------------------------------------------------------- */

const WuBuOSRmdirDecision *wubu_os_rmdir_trace_get(
        const WuBuOSRmdirContext *ctx, uint32_t index)
{
    if (!ctx || index >= ctx->trace_count) return NULL;
    return &ctx->trace[index];
}

uint32_t wubu_os_rmdir_trace_count(const WuBuOSRmdirContext *ctx)
{
    return ctx ? ctx->trace_count : 0u;
}

uint64_t wubu_os_rmdir_trace_digest(const WuBuOSRmdirContext *ctx)
{
    return ctx ? ctx->chain_digest : 0u;
}

void wubu_os_rmdir_stats(const WuBuOSRmdirContext *ctx,
                         WuBuOSRmdirStats *out)
{
    if (!out) return;
    if (!ctx) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = ctx->stats;
    out->chain_digest = ctx->chain_digest;
}

int wubu_os_rmdir_export_jsonl(const WuBuOSRmdirContext *ctx, FILE *fp)
{
    if (!ctx || !fp) return WUBU_OS_RMDIR_EINVAL;
    for (uint32_t i = 0u; i < ctx->trace_count; i++) {
        rmdir_emit_json(fp, &ctx->trace[i]);
    }
    if (fflush(fp) != 0) return WUBU_OS_RMDIR_EIO;
    return WUBU_OS_RMDIR_OK;
}

const char *wubu_os_rmdir_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_RMDIR_REASON_ALLOWED:       return "allowed";
    case WUBU_OS_RMDIR_REASON_OUTSIDE_VIEW:  return "outside_view";
    case WUBU_OS_RMDIR_REASON_CROSS_TASK:    return "cross_task";
    case WUBU_OS_RMDIR_REASON_NOT_OWNED:     return "not_owned";
    case WUBU_OS_RMDIR_REASON_NONEMPTY:      return "nonempty";
    case WUBU_OS_RMDIR_REASON_NOT_FOUND:     return "not_found";
    case WUBU_OS_RMDIR_REASON_NOT_DIRECTORY: return "not_directory";
    case WUBU_OS_RMDIR_REASON_SYMLINK:       return "symlink";
    case WUBU_OS_RMDIR_REASON_INVALID:       return "invalid";
    case WUBU_OS_RMDIR_REASON_BOUND:         return "bound";
    case WUBU_OS_RMDIR_REASON_IO:            return "io";
    case WUBU_OS_RMDIR_REASON_IDENTITY_CHANGED: return "identity_changed";
    default:                                 return "unknown";
    }
}

const char *wubu_os_rmdir_verdict_name(uint8_t verdict)
{
    switch (verdict) {
    case WUBU_OS_RMDIR_VERDICT_ALLOW: return "allow";
    case WUBU_OS_RMDIR_VERDICT_DENY:  return "deny";
    default:                          return "unknown";
    }
}

const char *wubu_os_rmdir_status_name(int status)
{
    switch (status) {
    case WUBU_OS_RMDIR_OK:        return "ok";
    case WUBU_OS_RMDIR_EINVAL:    return "invalid";
    case WUBU_OS_RMDIR_EOUTSIDE:  return "outside_view";
    case WUBU_OS_RMDIR_ECROSS:    return "cross_task";
    case WUBU_OS_RMDIR_ENOTOWNED: return "not_owned";
    case WUBU_OS_RMDIR_ENONEMPTY: return "nonempty";
    case WUBU_OS_RMDIR_ENOENT:    return "not_found";
    case WUBU_OS_RMDIR_ENOTDIR:   return "not_directory";
    case WUBU_OS_RMDIR_ESYMLINK:  return "symlink";
    case WUBU_OS_RMDIR_EBOUND:    return "bound";
    case WUBU_OS_RMDIR_EIO:       return "io";
    case WUBU_OS_RMDIR_EIDENTITY: return "identity_changed";
    default:                      return "unknown";
    }
}
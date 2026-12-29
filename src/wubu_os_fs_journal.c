/*
 * wubu_os_fs_journal.c -- Agent-native filesystem journal for WuBuOS.
 *
 * Staged mutations live in a private overlay until commit. Commits write all
 * replacement files plus rollback backups first, flip a PREPARED marker, apply
 * the renames, and only then flip COMMITTED. A crash at any point before
 * COMMITTED is rolled back by wubu_os_fs_journal_recover(), so no partial
 * commit is ever left in the workspace. Every access passes the fail-closed
 * permission gate, and the audit journal redacts secret paths and bytes.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_fs_journal.h"
#include "wubu_os_agent.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define FS_LOG_NAME        "journal.log"
#define FS_PLAN_NAME       "commit.plan"
#define FS_MARKER_NAME     "commit.marker"
#define FS_BACKUP_PREFIX   "commit_backup."
#define FS_COMMIT_PREPARED "PREPARED\n"
#define FS_COMMIT_DONE     "COMMITTED\n"

static int fs_copy_str(char *out, size_t cap, const char *src);
static int fs_join_suffix(char *out, size_t cap, const char *prefix,
                          const char *suffix);
static int fs_join(const char *root, const char *rel, char *out, size_t cap);

typedef struct {
    char rel[WUBU_OS_FS_PATH_MAX];
    char full[WUBU_OS_FS_PATH_MAX];
    char tmp_name[64];
    bool had_before;
    bool deleted;
} FsCommitEntry;

typedef struct {
    uint32_t index;
    bool had_before;
    char rel[WUBU_OS_FS_PATH_MAX];
    char tmp_name[64];
} FsPlanEntry;

/* ------------------------------------------------------------------------- */
/* Small POSIX helpers                                                       */
/* ------------------------------------------------------------------------- */

static int fs_write_all(int fd, const void *buf, size_t len)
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

static int fs_mkdir_p(const char *path)
{
    char tmp[WUBU_OS_FS_PATH_MAX];
    size_t len = strlen(path);
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    if (tmp[len - 1u] == '/' && len > 1u) tmp[len - 1u] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int fs_rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            char child[WUBU_OS_FS_PATH_MAX];
            if (fs_join(path, ent->d_name, child, sizeof(child)) != WUBU_OS_FS_OK) {
                (void)closedir(d);
                return -1;
            }
            (void)fs_rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void fs_sync_dir(const char *dir)
{
    int fd = open(dir, O_RDONLY);
    if (fd >= 0) {
        (void)fsync(fd);
        (void)close(fd);
    }
}

static int fs_write_file_raw(const char *path, const void *data, size_t len)
{
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    int rc = fs_write_all(fd, data, len);
    if (rc == 0) rc = fsync(fd);
    if (close(fd) != 0) rc = -1;
    return rc;
}

static int fs_write_file_atomic(const char *path, const void *data, size_t len)
{
    char tmp[WUBU_OS_FS_PATH_MAX];
    char suffix[48];
    snprintf(suffix, sizeof(suffix), ".swap_%ld", (long)getpid());
    if (fs_join_suffix(tmp, sizeof(tmp), path, suffix) != WUBU_OS_FS_OK) return -1;
    if (fs_write_file_raw(tmp, data, len) != 0) {
        (void)unlink(tmp);
        return -1;
    }
    if (rename(tmp, path) != 0) {
        (void)unlink(tmp);
        return -1;
    }
    char dir[WUBU_OS_FS_PATH_MAX];
    (void)fs_copy_str(dir, sizeof(dir), path);
    char *slash = strrchr(dir, '/');
    if (slash) {
        if (slash == dir) dir[1] = '\0';
        else *slash = '\0';
        fs_sync_dir(dir);
    }
    return 0;
}

static int fs_read_file_alloc(const char *path, size_t max_bytes,
                              unsigned char **out, size_t *out_len)
{
    *out = NULL;
    *out_len = 0u;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return (errno == ENOENT) ? 1 : -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        (void)close(fd);
        return -1;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)max_bytes) {
        (void)close(fd);
        return -2;
    }
    size_t len = (size_t)st.st_size;
    unsigned char *buf = NULL;
    if (len > 0u) {
        buf = malloc(len);
        if (!buf) {
            (void)close(fd);
            return -3;
        }
    }
    size_t done = 0u;
    while (done < len) {
        ssize_t n = read(fd, buf + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf);
            (void)close(fd);
            return -1;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    (void)close(fd);
    *out = buf;
    *out_len = done;
    return 0;
}

static void fs_sha256_hex(const void *data, size_t len,
                          char out[WUBU_OS_FS_SHA_HEX_SIZE])
{
    static const char hex[] = "0123456789abcdef";
    uint8_t digest[WUBU_OS_AGENT_SHA256_BYTES];
    (void)wubu_os_agent_sha256(data, len, digest);
    for (size_t i = 0u; i < WUBU_OS_AGENT_SHA256_BYTES; i++) {
        out[i * 2u] = hex[(digest[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = hex[digest[i] & 0x0Fu];
    }
    out[64] = '\0';
}

static int fs_copy_str(char *out, size_t cap, const char *src)
{
    size_t len = strlen(src);
    if (len + 1u > cap) return WUBU_OS_FS_EBOUND;
    memcpy(out, src, len + 1u);
    return WUBU_OS_FS_OK;
}

static int fs_join_suffix(char *out, size_t cap, const char *prefix,
                          const char *suffix)
{
    size_t plen = strlen(prefix);
    size_t slen = strlen(suffix);
    if (plen + slen + 1u > cap) return WUBU_OS_FS_EBOUND;
    memcpy(out, prefix, plen);
    memcpy(out + plen, suffix, slen + 1u);
    return WUBU_OS_FS_OK;
}

static int fs_join(const char *root, const char *rel,
                   char *out, size_t cap)
{
    size_t rlen = strlen(root);
    size_t llen = strlen(rel);
    bool root_slash = (rlen == 1u && root[0] == '/');
    size_t need = rlen + (root_slash ? 0u : 1u) + llen + 1u;
    if (need > cap) return WUBU_OS_FS_EBOUND;
    memcpy(out, root, rlen);
    size_t pos = rlen;
    if (!root_slash) out[pos++] = '/';
    memcpy(out + pos, rel, llen + 1u);
    return WUBU_OS_FS_OK;
}

static bool fs_within_root(const char *root, const char *candidate)
{
    if (strcmp(root, "/") == 0) return candidate[0] == '/';
    size_t rlen = strlen(root);
    if (strncmp(candidate, root, rlen) != 0) return false;
    return candidate[rlen] == '\0' || candidate[rlen] == '/';
}

static int fs_parent_is_dir(const WuBuOSFsJournal *j, const char *rel)
{
    char full[WUBU_OS_FS_PATH_MAX];
    int rc = fs_join(j->root_real, rel, full, sizeof(full));
    if (rc != WUBU_OS_FS_OK) return rc;
    char *slash = strrchr(full, '/');
    if (!slash) return WUBU_OS_FS_EINVAL;
    if (slash == full) slash[1] = '\0';
    else *slash = '\0';
    struct stat st;
    if (stat(full, &st) != 0 || !S_ISDIR(st.st_mode)) return WUBU_OS_FS_EIO;
    return WUBU_OS_FS_OK;
}

/* ------------------------------------------------------------------------- */
/* Path normalization and fail-closed authorization                          */
/* ------------------------------------------------------------------------- */

static int fs_normalize_path(const WuBuOSFsJournal *j, const char *raw,
                             char *rel_out, bool *escaped_out)
{
    *escaped_out = false;
    rel_out[0] = '\0';
    if (!raw || !*raw) return WUBU_OS_FS_EINVAL;

    const char *p = raw;
    if (raw[0] == '/') {
        if (strcmp(j->root_real, "/") == 0) {
            p = raw;
        } else {
            size_t rlen = strlen(j->root_real);
            if (strncmp(raw, j->root_real, rlen) != 0 ||
                !(raw[rlen] == '\0' || raw[rlen] == '/')) {
                *escaped_out = true;
                return WUBU_OS_FS_OK;
            }
            p = raw + rlen;
        }
    }

    char norm[WUBU_OS_FS_PATH_MAX];
    size_t out_len = 0u;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *comp = p;
        while (*p && *p != '/') p++;
        size_t clen = (size_t)(p - comp);
        for (size_t i = 0u; i < clen; i++) {
            unsigned char c = (unsigned char)comp[i];
            if (c < 0x20u || c == 0x7fu) return WUBU_OS_FS_EINVAL;
        }
        if (clen == 1u && comp[0] == '.') continue;
        if (clen == 2u && comp[0] == '.' && comp[1] == '.') {
            *escaped_out = true;
            return WUBU_OS_FS_OK;
        }
        if (clen >= sizeof(norm)) return WUBU_OS_FS_EBOUND;
        if (out_len > 0u) {
            if (out_len + 1u >= sizeof(norm)) return WUBU_OS_FS_EBOUND;
            norm[out_len++] = '/';
        }
        if (out_len + clen >= sizeof(norm)) return WUBU_OS_FS_EBOUND;
        memcpy(norm + out_len, comp, clen);
        out_len += clen;
    }
    if (out_len == 0u) {
        *escaped_out = true;
        return WUBU_OS_FS_OK;
    }
    norm[out_len] = '\0';

    /* Walk every existing prefix and refuse symlinks that leave the root. */
    char run[WUBU_OS_FS_PATH_MAX];
    (void)fs_copy_str(run, sizeof(run), j->root_real);
    const char *q = norm;
    while (*q) {
        const char *slash = strchr(q, '/');
        size_t clen = slash ? (size_t)(slash - q) : strlen(q);
        size_t rlen = strlen(run);
        bool root_slash = (rlen == 1u && run[0] == '/');
        if (rlen + (root_slash ? 0u : 1u) + clen >= sizeof(run)) {
            return WUBU_OS_FS_EBOUND;
        }
        if (!root_slash) run[rlen++] = '/';
        memcpy(run + rlen, q, clen);
        run[rlen + clen] = '\0';

        struct stat st;
        if (lstat(run, &st) == 0) {
            char *resolved = realpath(run, NULL);
            if (!resolved) {
                if (S_ISLNK(st.st_mode)) {
                    *escaped_out = true;
                    return WUBU_OS_FS_OK;
                }
            } else {
                bool within = fs_within_root(j->root_real, resolved);
                free(resolved);
                if (!within) {
                    *escaped_out = true;
                    return WUBU_OS_FS_OK;
                }
            }
        } else if (errno == ENOENT) {
            break;
        } else {
            return WUBU_OS_FS_EIO;
        }
        if (!slash) break;
        q = slash + 1;
    }

    if (strlen(norm) >= WUBU_OS_FS_PATH_MAX) return WUBU_OS_FS_EBOUND;
    strcpy(rel_out, norm);
    return WUBU_OS_FS_OK;
}

static bool fs_raw_is_secret(const WuBuOSFsJournal *j, const char *path)
{
    if (!path) return false;
    for (uint32_t i = 0u; i < j->cfg.secret_pattern_count; i++) {
        const char *pat = j->cfg.secret_patterns[i];
        if (pat[0] && strstr(path, pat)) return true;
    }
    return false;
}

bool wubu_os_fs_journal_path_is_secret(const WuBuOSFsJournal *j,
                                       const char *path)
{
    if (!j || !path) return false;
    return fs_raw_is_secret(j, path);
}

static bool fs_rule_matches(const WuBuOSFsRule *r, const char *rel,
                            WuBuOSFsAccess access, bool secret)
{
    uint32_t bit = 1u << (uint32_t)access;
    if ((r->access_mask & bit) == 0u) return false;
    if (secret && r->prefix && r->perm == WUBU_OS_FS_PERM_ALLOW) return false;
    if (!r->prefix) return strcmp(r->pattern, rel) == 0;
    size_t plen = strlen(r->pattern);
    if (plen == 0u) return false;
    if (strncmp(rel, r->pattern, plen) != 0) return false;
    return rel[plen] == '\0' || rel[plen] == '/';
}

static WuBuOSFsPermission fs_evaluate(const WuBuOSFsJournal *j,
                                      const char *rel,
                                      WuBuOSFsAccess access)
{
    bool secret = fs_raw_is_secret(j, rel);
    bool saw_allow = false;
    bool saw_ask = false;
    for (uint32_t i = 0u; i < j->cfg.rule_count; i++) {
        const WuBuOSFsRule *r = &j->cfg.rules[i];
        if (!fs_rule_matches(r, rel, access, secret)) continue;
        if (r->perm == WUBU_OS_FS_PERM_DENY) return WUBU_OS_FS_PERM_DENY;
        if (r->perm == WUBU_OS_FS_PERM_ASK) saw_ask = true;
        else if (r->perm == WUBU_OS_FS_PERM_ALLOW) saw_allow = true;
    }
    if (saw_ask) return WUBU_OS_FS_PERM_ASK;
    return saw_allow ? WUBU_OS_FS_PERM_ALLOW : WUBU_OS_FS_PERM_DENY;
}

static void fs_log(const WuBuOSFsJournal *j, const char *fmt, ...)
{
    char line[WUBU_OS_FS_PATH_MAX + 512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n >= sizeof(line)) n = (int)sizeof(line) - 1;

    char path[WUBU_OS_FS_PATH_MAX];
    if (fs_join(j->journal_real, FS_LOG_NAME, path, sizeof(path)) != WUBU_OS_FS_OK) {
        return;
    }
    int fd = open(path, O_CREAT | O_APPEND | O_WRONLY, 0600);
    if (fd < 0) return;
    (void)fs_write_all(fd, line, (size_t)n);
    (void)fsync(fd);
    (void)close(fd);
}

static int fs_authorize(WuBuOSFsJournal *j, const char *path,
                        WuBuOSFsAccess access, char *rel_out, bool *secret_out)
{
    if (!j || !j->ready || !path) return WUBU_OS_FS_EINVAL;
    char rel[WUBU_OS_FS_PATH_MAX];
    bool escaped = false;
    int rc = fs_normalize_path(j, path, rel, &escaped);
    bool secret = fs_raw_is_secret(j, path);
    if (rc != WUBU_OS_FS_OK) return rc;
    if (escaped) {
        j->stats.denied_escapes++;
        j->stats.denied_accesses++;
        if (secret) j->stats.redacted_entries++;
        fs_log(j, "deny access=%s path=%s escape=true secret=%d\n",
               wubu_os_fs_journal_access_name(access),
               secret ? "<redacted>" : path, secret ? 1 : 0);
        return WUBU_OS_FS_EPERM;
    }
    secret = fs_raw_is_secret(j, rel);
    WuBuOSFsPermission perm = fs_evaluate(j, rel, access);
    if (perm != WUBU_OS_FS_PERM_ALLOW) {
        j->stats.denied_accesses++;
        if (secret) j->stats.redacted_entries++;
        fs_log(j, "deny access=%s path=%s perm=%s secret=%d\n",
               wubu_os_fs_journal_access_name(access),
               secret ? "<redacted>" : rel,
               wubu_os_fs_journal_perm_name(perm), secret ? 1 : 0);
        return WUBU_OS_FS_EPERM;
    }
    j->stats.allowed_accesses++;
    if (secret) j->stats.redacted_entries++;
    fs_log(j, "allow access=%s path=%s secret=%d\n",
           wubu_os_fs_journal_access_name(access),
           secret ? "<redacted>" : rel, secret ? 1 : 0);
    if (rel_out) strcpy(rel_out, rel);
    if (secret_out) *secret_out = secret;
    return WUBU_OS_FS_OK;
}

/* ------------------------------------------------------------------------- */
/* Mutation and snapshot storage                                             */
/* ------------------------------------------------------------------------- */

static void fs_mutation_release(WuBuOSFsMutation *m)
{
    if (!m) return;
    free(m->before);
    free(m->after);
    memset(m, 0, sizeof(*m));
}

static void fs_clear_mutations(WuBuOSFsJournal *j)
{
    for (size_t i = 0u; i < j->mutation_count; i++) {
        fs_mutation_release(&j->mutations[i]);
    }
    free(j->mutations);
    j->mutations = NULL;
    j->mutation_count = 0u;
    j->mutation_capacity = 0u;
}

static void fs_clear_snapshots(WuBuOSFsJournal *j)
{
    for (size_t i = 0u; i < j->snapshot_count; i++) {
        for (size_t k = 0u; k < j->snapshots[i].mutation_count; k++) {
            fs_mutation_release(&j->snapshots[i].mutations[k]);
        }
        free(j->snapshots[i].mutations);
    }
    free(j->snapshots);
    j->snapshots = NULL;
    j->snapshot_count = 0u;
    j->snapshot_capacity = 0u;
}

static int fs_mutation_clone(WuBuOSFsMutation *dst, const WuBuOSFsMutation *src)
{
    memset(dst, 0, sizeof(*dst));
    strcpy(dst->path, src->path);
    dst->secret = src->secret;
    dst->kind = src->kind;
    dst->existed_before = src->existed_before;
    dst->has_after = src->has_after;
    dst->deleted = src->deleted;
    dst->before_len = src->before_len;
    dst->after_len = src->after_len;
    strcpy(dst->before_sha, src->before_sha);
    strcpy(dst->after_sha, src->after_sha);
    dst->seq = src->seq;
    if (src->before && src->before_len > 0u) {
        dst->before = malloc(src->before_len);
        if (!dst->before) return WUBU_OS_FS_ENOMEM;
        memcpy(dst->before, src->before, src->before_len);
    }
    if (src->after && src->after_len > 0u) {
        dst->after = malloc(src->after_len);
        if (!dst->after) {
            free(dst->before);
            dst->before = NULL;
            return WUBU_OS_FS_ENOMEM;
        }
        memcpy(dst->after, src->after, src->after_len);
    }
    return WUBU_OS_FS_OK;
}

static WuBuOSFsMutation *fs_find_mutation(WuBuOSFsJournal *j, const char *rel)
{
    for (size_t i = 0u; i < j->mutation_count; i++) {
        if (strcmp(j->mutations[i].path, rel) == 0) return &j->mutations[i];
    }
    return NULL;
}

static int fs_ensure_mutation(WuBuOSFsJournal *j, const char *rel, bool secret,
                              WuBuOSFsMutation **out)
{
    WuBuOSFsMutation *found = fs_find_mutation(j, rel);
    if (found) {
        *out = found;
        return WUBU_OS_FS_OK;
    }
    if (j->mutation_count >= (size_t)j->cfg.max_mutations) {
        return WUBU_OS_FS_EBOUND;
    }
    if (j->mutation_count == j->mutation_capacity) {
        size_t next = j->mutation_capacity == 0u ? 8u : j->mutation_capacity * 2u;
        if (next > (size_t)j->cfg.max_mutations) next = (size_t)j->cfg.max_mutations;
        WuBuOSFsMutation *arr = realloc(j->mutations, next * sizeof(*arr));
        if (!arr) return WUBU_OS_FS_ENOMEM;
        j->mutations = arr;
        j->mutation_capacity = next;
    }
    WuBuOSFsMutation *m = &j->mutations[j->mutation_count];
    memset(m, 0, sizeof(*m));
    strcpy(m->path, rel);
    m->secret = secret;
    m->kind = WUBU_OS_FS_MUTATION_WRITE;
    m->seq = j->next_seq++;

    char full[WUBU_OS_FS_PATH_MAX];
    int rc = fs_join(j->root_real, rel, full, sizeof(full));
    if (rc != WUBU_OS_FS_OK) {
        fs_mutation_release(m);
        return rc;
    }
    unsigned char *before = NULL;
    size_t before_len = 0u;
    int r = fs_read_file_alloc(full, j->cfg.max_value_bytes, &before, &before_len);
    if (r == 0) {
        m->existed_before = true;
        m->before = before;
        m->before_len = before_len;
    } else if (r == 1) {
        m->existed_before = false;
    } else if (r == -2) {
        return WUBU_OS_FS_EBOUND;
    } else if (r == -3) {
        return WUBU_OS_FS_ENOMEM;
    } else {
        return WUBU_OS_FS_EIO;
    }
    fs_sha256_hex(m->before, m->before_len, m->before_sha);
    j->mutation_count++;
    *out = &j->mutations[j->mutation_count - 1u];
    return WUBU_OS_FS_OK;
}

/* ------------------------------------------------------------------------- */
/* Commit / recovery                                                         */
/* ------------------------------------------------------------------------- */

static int fs_commit_paths(const WuBuOSFsJournal *j, char *plan, size_t plan_cap,
                           char *marker, size_t marker_cap)
{
    int rc = fs_join(j->journal_real, FS_PLAN_NAME, plan, plan_cap);
    if (rc != WUBU_OS_FS_OK) return rc;
    return fs_join(j->journal_real, FS_MARKER_NAME, marker, marker_cap);
}

static int fs_backup_path(const WuBuOSFsJournal *j, uint32_t index,
                          char *out, size_t cap)
{
    char suffix[32];
    snprintf(suffix, sizeof(suffix), "%s%u", FS_BACKUP_PREFIX, index);
    return fs_join(j->journal_real, suffix, out, cap);
}

static int fs_sibling_path(const char *full, const char *name,
                           char *out, size_t cap)
{
    const char *slash = strrchr(full, '/');
    if (!slash) return WUBU_OS_FS_EINVAL;
    size_t prefix_len = (size_t)(slash - full) + 1u;
    if (prefix_len + strlen(name) + 1u > cap) return WUBU_OS_FS_EBOUND;
    memcpy(out, full, prefix_len);
    strcpy(out + prefix_len, name);
    return WUBU_OS_FS_OK;
}

static int fs_target_paths(const WuBuOSFsJournal *j, const char *rel,
                           uint32_t index, char *full, size_t full_cap,
                           char *tmp_name, size_t tmp_name_cap,
                           char *tmp_full, size_t tmp_full_cap)
{
    int rc = fs_join(j->root_real, rel, full, full_cap);
    if (rc != WUBU_OS_FS_OK) return rc;
    int n = snprintf(tmp_name, tmp_name_cap, "wubu_tmp_%ld_%u",
                     (long)getpid(), index);
    if (n < 0 || (size_t)n >= tmp_name_cap) return WUBU_OS_FS_EBOUND;
    return fs_sibling_path(full, tmp_name, tmp_full, tmp_full_cap);
}

static int fs_restore_target(const WuBuOSFsJournal *j, const char *full,
                             const char *backup, bool had_before,
                             uint32_t index)
{
    if (had_before) {
        unsigned char *data = NULL;
        size_t len = 0u;
        int r = fs_read_file_alloc(backup, j->cfg.max_value_bytes, &data, &len);
        if (r != 0) {
            fs_log(j, "recover_missing_backup index=%u\n", index);
            return WUBU_OS_FS_EIO;
        }
        int w = fs_write_file_atomic(full, data, len);
        free(data);
        if (w != 0) return WUBU_OS_FS_EIO;
    } else {
        if (unlink(full) != 0 && errno != ENOENT) return WUBU_OS_FS_EIO;
        char dir[WUBU_OS_FS_PATH_MAX];
        (void)fs_copy_str(dir, sizeof(dir), full);
        char *slash = strrchr(dir, '/');
        if (slash) {
            if (slash == dir) dir[1] = '\0';
            else *slash = '\0';
            fs_sync_dir(dir);
        }
    }
    return WUBU_OS_FS_OK;
}

static bool fs_plan_tmp_name_valid(const char *name)
{
    size_t len = strlen(name);
    if (len == 0u || len >= 64u) return false;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return false;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)name[i];
        if (c == '/' || c < 0x20u || c == 0x7fu) return false;
    }
    return true;
}

static bool fs_recovery_path_contained(const WuBuOSFsJournal *j,
                                       const char *rel)
{
    char run[WUBU_OS_FS_PATH_MAX];
    if (fs_copy_str(run, sizeof(run), j->root_real) != WUBU_OS_FS_OK) {
        return false;
    }
    const char *q = rel;
    while (*q) {
        const char *slash = strchr(q, '/');
        size_t clen = slash ? (size_t)(slash - q) : strlen(q);
        size_t rlen = strlen(run);
        bool root_slash = (rlen == 1u && run[0] == '/');
        if (rlen + (root_slash ? 0u : 1u) + clen >= sizeof(run)) return false;
        if (!root_slash) run[rlen++] = '/';
        memcpy(run + rlen, q, clen);
        run[rlen + clen] = '\0';
        struct stat st;
        if (lstat(run, &st) != 0) {
            return errno == ENOENT;
        }
        if (S_ISLNK(st.st_mode)) return false;
        if (!slash) {
            if (!S_ISREG(st.st_mode)) return false;
            break;
        }
        if (!S_ISDIR(st.st_mode)) return false;
        q = slash + 1;
    }
    return true;
}

static int fs_parse_plan(const WuBuOSFsJournal *j, const char *plan_path,
                         FsPlanEntry **out_entries, size_t *out_count)
{
    *out_entries = NULL;
    *out_count = 0u;
    FILE *fp = fopen(plan_path, "r");
    if (!fp) return WUBU_OS_FS_EIO;
    FsPlanEntry *entries = NULL;
    size_t count = 0u;
    size_t cap = 0u;
    int rc = WUBU_OS_FS_OK;
    char line[WUBU_OS_FS_PATH_MAX * 2u + 128u];
    while (fgets(line, sizeof(line), fp) != NULL) {
        unsigned int index = 0u;
        int had_before = 0;
        char raw_rel[WUBU_OS_FS_PATH_MAX];
        char tmp_name[64];
        raw_rel[0] = '\0';
        tmp_name[0] = '\0';
        if (sscanf(line, "%u\t%d\t%1023[^\t\n]\t%63[^\t\n]",
                   &index, &had_before, raw_rel, tmp_name) != 4) {
            rc = WUBU_OS_FS_EINVAL;
            break;
        }
        if (index != (unsigned int)count) {
            rc = WUBU_OS_FS_EINVAL;
            break;
        }
        char rel[WUBU_OS_FS_PATH_MAX];
        bool escaped = false;
        int nrc = fs_normalize_path(j, raw_rel, rel, &escaped);
        if (nrc != WUBU_OS_FS_OK || escaped) {
            rc = WUBU_OS_FS_EINVAL;
            break;
        }
        if (!fs_recovery_path_contained(j, rel)) {
            rc = WUBU_OS_FS_EINVAL;
            break;
        }
        if (!fs_plan_tmp_name_valid(tmp_name)) {
            rc = WUBU_OS_FS_EINVAL;
            break;
        }
        if (count >= 65536u) {
            rc = WUBU_OS_FS_EBOUND;
            break;
        }
        if (count == cap) {
            size_t next = cap == 0u ? 8u : cap * 2u;
            FsPlanEntry *arr = realloc(entries, next * sizeof(*arr));
            if (!arr) {
                rc = WUBU_OS_FS_ENOMEM;
                break;
            }
            entries = arr;
            cap = next;
        }
        FsPlanEntry *e = &entries[count];
        e->index = (uint32_t)index;
        e->had_before = had_before != 0;
        memcpy(e->rel, rel, strlen(rel) + 1u);
        memcpy(e->tmp_name, tmp_name, strlen(tmp_name) + 1u);
        count++;
    }
    if (ferror(fp) != 0 && rc == WUBU_OS_FS_OK) rc = WUBU_OS_FS_EIO;
    (void)fclose(fp);
    if (rc != WUBU_OS_FS_OK) {
        free(entries);
        return rc;
    }
    *out_entries = entries;
    *out_count = count;
    return WUBU_OS_FS_OK;
}

static int fs_recover_commit(WuBuOSFsJournal *j, uint64_t *out_rolled_back)
{
    char plan_path[WUBU_OS_FS_PATH_MAX];
    char marker_path[WUBU_OS_FS_PATH_MAX];
    int rc = fs_commit_paths(j, plan_path, sizeof(plan_path),
                             marker_path, sizeof(marker_path));
    if (rc != WUBU_OS_FS_OK) return rc;

    bool plan_exists = (access(plan_path, F_OK) == 0);
    bool marker_exists = (access(marker_path, F_OK) == 0);
    if (!plan_exists && !marker_exists) {
        if (out_rolled_back) *out_rolled_back = 0u;
        return WUBU_OS_FS_OK;
    }

    bool committed = false;
    if (marker_exists) {
        char buf[64];
        int fd = open(marker_path, O_RDONLY);
        if (fd >= 0) {
            ssize_t n = read(fd, buf, sizeof(buf) - 1u);
            (void)close(fd);
            if (n > 0) {
                buf[n] = '\0';
                committed = (strncmp(buf, "COMMITTED", 9) == 0);
            }
        }
    }

    uint64_t rolled = 0u;
    if (plan_exists) {
        FsPlanEntry *entries = NULL;
        size_t count = 0u;
        int prc = fs_parse_plan(j, plan_path, &entries, &count);
        if (prc != WUBU_OS_FS_OK) {
            j->stats.recovery_rejections++;
            fs_log(j, "recover_reject reason=invalid_plan committed=%d\n",
                   committed ? 1 : 0);
            return WUBU_OS_FS_EIO;
        }
        for (size_t i = 0u; i < count; i++) {
            const FsPlanEntry *pe = &entries[i];
            char full[WUBU_OS_FS_PATH_MAX];
            if (fs_join(j->root_real, pe->rel, full, sizeof(full)) == WUBU_OS_FS_OK) {
                char tmp_from_plan[WUBU_OS_FS_PATH_MAX];
                if (fs_sibling_path(full, pe->tmp_name, tmp_from_plan,
                                    sizeof(tmp_from_plan)) == WUBU_OS_FS_OK) {
                    (void)unlink(tmp_from_plan);
                }
                if (!committed) {
                    char backup[WUBU_OS_FS_PATH_MAX];
                    int brc = fs_backup_path(j, pe->index, backup, sizeof(backup));
                    if (brc == WUBU_OS_FS_OK) {
                        int rrc = fs_restore_target(j, full, backup,
                                                    pe->had_before, pe->index);
                        if (rrc == WUBU_OS_FS_OK) rolled++;
                    }
                }
            }
            char backup[WUBU_OS_FS_PATH_MAX];
            if (fs_backup_path(j, pe->index, backup, sizeof(backup)) == WUBU_OS_FS_OK) {
                (void)unlink(backup);
            }
        }
        free(entries);
    }

    (void)unlink(plan_path);
    (void)unlink(marker_path);
    fs_sync_dir(j->journal_real);

    if (!committed && rolled > 0u) {
        j->stats.recovered_crashes++;
        j->stats.commit_rollbacks++;
    }
    fs_log(j, "recover committed=%d rolled_back=%llu\n",
           committed ? 1 : 0, (unsigned long long)rolled);
    if (out_rolled_back) *out_rolled_back = rolled;
    return WUBU_OS_FS_OK;
}

static void fs_cleanup_commit_artifacts(const WuBuOSFsJournal *j,
                                        FsCommitEntry *entries, size_t count)
{
    char plan[WUBU_OS_FS_PATH_MAX];
    char marker[WUBU_OS_FS_PATH_MAX];
    if (fs_commit_paths(j, plan, sizeof(plan), marker, sizeof(marker)) == WUBU_OS_FS_OK) {
        (void)unlink(plan);
        (void)unlink(marker);
    }
    for (size_t i = 0u; i < count; i++) {
        char backup[WUBU_OS_FS_PATH_MAX];
        if (fs_backup_path(j, (uint32_t)i, backup, sizeof(backup)) == WUBU_OS_FS_OK) {
            (void)unlink(backup);
        }
        if (entries[i].tmp_name[0]) {
            char tmp_full[WUBU_OS_FS_PATH_MAX];
            if (fs_sibling_path(entries[i].full, entries[i].tmp_name,
                                tmp_full, sizeof(tmp_full)) == WUBU_OS_FS_OK) {
                (void)unlink(tmp_full);
            }
        }
    }
    fs_sync_dir(j->journal_real);
}

static int fs_base_matches_before(const WuBuOSFsJournal *j,
                                  const WuBuOSFsMutation *m)
{
    char full[WUBU_OS_FS_PATH_MAX];
    int rc = fs_join(j->root_real, m->path, full, sizeof(full));
    if (rc != WUBU_OS_FS_OK) return rc;
    unsigned char *cur = NULL;
    size_t cur_len = 0u;
    int r = fs_read_file_alloc(full, j->cfg.max_value_bytes, &cur, &cur_len);
    if (r == 1) return m->existed_before ? WUBU_OS_FS_ECONFLICT : WUBU_OS_FS_OK;
    if (r != 0) return WUBU_OS_FS_EIO;
    if (!m->existed_before) {
        free(cur);
        return WUBU_OS_FS_ECONFLICT;
    }
    char sha[WUBU_OS_FS_SHA_HEX_SIZE];
    fs_sha256_hex(cur, cur_len, sha);
    free(cur);
    return strcmp(sha, m->before_sha) == 0 ? WUBU_OS_FS_OK : WUBU_OS_FS_ECONFLICT;
}

/* ------------------------------------------------------------------------- */
/* Public API                                                                */
/* ------------------------------------------------------------------------- */

void wubu_os_fs_journal_default_config(WuBuOSFsConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_value_bytes = 4u * 1024u * 1024u;
    cfg->max_mutations = 256u;
    cfg->max_snapshots = 64u;
    cfg->recover_on_open = true;
    static const char *const defaults[] = {
        ".ssh", "id_rsa", "id_ed25519", ".env",
        "secret", "token", "credential", "password"
    };
    for (size_t i = 0u; i < sizeof(defaults) / sizeof(defaults[0]); i++) {
        if (cfg->secret_pattern_count >= WUBU_OS_FS_MAX_SECRET_PATTERNS) break;
        snprintf(cfg->secret_patterns[cfg->secret_pattern_count],
                 WUBU_OS_FS_SECRET_MAX, "%s", defaults[i]);
        cfg->secret_pattern_count++;
    }
}

int wubu_os_fs_journal_validate_config(const WuBuOSFsConfig *cfg)
{
    if (!cfg) return WUBU_OS_FS_EINVAL;
    if (cfg->workspace_root[0] == '\0') return WUBU_OS_FS_EINVAL;
    if (cfg->journal_dir[0] == '\0') return WUBU_OS_FS_EINVAL;
    if (cfg->max_value_bytes == 0u) return WUBU_OS_FS_EINVAL;
    if (cfg->max_mutations == 0u) return WUBU_OS_FS_EINVAL;
    if (cfg->max_snapshots == 0u) return WUBU_OS_FS_EINVAL;
    if (cfg->rule_count > WUBU_OS_FS_MAX_RULES) return WUBU_OS_FS_EINVAL;
    if (cfg->secret_pattern_count > WUBU_OS_FS_MAX_SECRET_PATTERNS) return WUBU_OS_FS_EINVAL;
    for (uint32_t i = 0u; i < cfg->rule_count; i++) {
        const WuBuOSFsRule *r = &cfg->rules[i];
        if (r->pattern[0] == '\0') return WUBU_OS_FS_EINVAL;
        if ((r->access_mask & ~WUBU_OS_FS_ACCESS_ALL_BITS) != 0u) return WUBU_OS_FS_EINVAL;
        if (r->access_mask == 0u) return WUBU_OS_FS_EINVAL;
        if (r->perm != WUBU_OS_FS_PERM_ALLOW &&
            r->perm != WUBU_OS_FS_PERM_DENY &&
            r->perm != WUBU_OS_FS_PERM_ASK) return WUBU_OS_FS_EINVAL;
    }
    struct stat st;
    if (stat(cfg->workspace_root, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return WUBU_OS_FS_EINVAL;
    }
    return WUBU_OS_FS_OK;
}

int wubu_os_fs_journal_init(WuBuOSFsJournal *j, const WuBuOSFsConfig *cfg)
{
    if (!j || !cfg) return WUBU_OS_FS_EINVAL;
    memset(j, 0, sizeof(*j));
    if (wubu_os_fs_journal_validate_config(cfg) != WUBU_OS_FS_OK) {
        return WUBU_OS_FS_EINVAL;
    }
    j->cfg = *cfg;
    char *root = realpath(cfg->workspace_root, NULL);
    if (!root) return WUBU_OS_FS_EINVAL;
    int rc = fs_copy_str(j->root_real, sizeof(j->root_real), root);
    free(root);
    if (rc != WUBU_OS_FS_OK) return rc;

    if (fs_mkdir_p(cfg->journal_dir) != 0) return WUBU_OS_FS_EIO;
    char *jrn = realpath(cfg->journal_dir, NULL);
    if (!jrn) return WUBU_OS_FS_EIO;
    rc = fs_copy_str(j->journal_real, sizeof(j->journal_real), jrn);
    free(jrn);
    if (rc != WUBU_OS_FS_OK) return rc;

    j->next_snapshot_id = 1u;
    j->next_seq = 1u;
    j->ready = true;

    if (j->cfg.recover_on_open) {
        uint64_t rolled = 0u;
        int rrc = wubu_os_fs_journal_recover(j, &rolled);
        if (rrc != WUBU_OS_FS_OK) {
            wubu_os_fs_journal_destroy(j);
            return rrc;
        }
    }
    fs_log(j, "open root=%s journal=%s\n", j->root_real, j->journal_real);
    return WUBU_OS_FS_OK;
}

void wubu_os_fs_journal_destroy(WuBuOSFsJournal *j)
{
    if (!j) return;
    fs_clear_mutations(j);
    fs_clear_snapshots(j);
    memset(j, 0, sizeof(*j));
}

int wubu_os_fs_journal_add_rule(WuBuOSFsJournal *j, const char *pattern,
                                bool prefix, uint32_t access_mask,
                                WuBuOSFsPermission perm)
{
    if (!j || !pattern || !*pattern) return WUBU_OS_FS_EINVAL;
    if (j->cfg.rule_count >= WUBU_OS_FS_MAX_RULES) return WUBU_OS_FS_EBOUND;
    if ((access_mask & ~WUBU_OS_FS_ACCESS_ALL_BITS) != 0u || access_mask == 0u) {
        return WUBU_OS_FS_EINVAL;
    }
    if (perm != WUBU_OS_FS_PERM_ALLOW && perm != WUBU_OS_FS_PERM_DENY &&
        perm != WUBU_OS_FS_PERM_ASK) return WUBU_OS_FS_EINVAL;

    char rel[WUBU_OS_FS_PATH_MAX];
    bool escaped = false;
    int rc = fs_normalize_path(j, pattern, rel, &escaped);
    if (rc != WUBU_OS_FS_OK) return rc;
    if (escaped) return WUBU_OS_FS_EPERM;

    WuBuOSFsRule *r = &j->cfg.rules[j->cfg.rule_count];
    memset(r, 0, sizeof(*r));
    strcpy(r->pattern, rel);
    r->prefix = prefix;
    r->access_mask = access_mask;
    r->perm = perm;
    j->cfg.rule_count++;
    return WUBU_OS_FS_OK;
}

int wubu_os_fs_journal_check(WuBuOSFsJournal *j, const char *path,
                             WuBuOSFsAccess access,
                             WuBuOSFsPermission *out_perm)
{
    if (!j || !path || (uint32_t)access >= WUBU_OS_FS_ACCESS_COUNT) {
        return WUBU_OS_FS_EINVAL;
    }
    if (out_perm) *out_perm = WUBU_OS_FS_PERM_DENY;
    int rc = fs_authorize(j, path, access, NULL, NULL);
    if (rc == WUBU_OS_FS_OK && out_perm) *out_perm = WUBU_OS_FS_PERM_ALLOW;
    return rc;
}

int wubu_os_fs_journal_stage_write(WuBuOSFsJournal *j, const char *path,
                                   const void *data, size_t len)
{
    if (!j || !j->ready || !path) return WUBU_OS_FS_EINVAL;
    if (!data && len > 0u) return WUBU_OS_FS_EINVAL;
    if (len > j->cfg.max_value_bytes) return WUBU_OS_FS_EBOUND;

    char rel[WUBU_OS_FS_PATH_MAX];
    bool secret = false;
    int rc = fs_authorize(j, path, WUBU_OS_FS_ACCESS_WRITE, rel, &secret);
    if (rc != WUBU_OS_FS_OK) return rc;

    rc = fs_parent_is_dir(j, rel);
    if (rc != WUBU_OS_FS_OK) return rc;

    WuBuOSFsMutation *m = NULL;
    rc = fs_ensure_mutation(j, rel, secret, &m);
    if (rc != WUBU_OS_FS_OK) return rc;

    unsigned char *copy = NULL;
    if (len > 0u) {
        copy = malloc(len);
        if (!copy) return WUBU_OS_FS_ENOMEM;
        memcpy(copy, data, len);
    }
    free(m->after);
    m->after = copy;
    m->after_len = len;
    m->has_after = true;
    m->deleted = false;
    m->kind = WUBU_OS_FS_MUTATION_WRITE;
    fs_sha256_hex(data ? data : "", len, m->after_sha);
    j->stats.staged_writes++;
    if (secret) j->stats.redacted_entries++;
    fs_log(j, "stage op=write path=%s bytes=%zu sha=%s secret=%d\n",
           secret ? "<redacted>" : m->path, len, m->after_sha,
           secret ? 1 : 0);
    return WUBU_OS_FS_OK;
}

int wubu_os_fs_journal_stage_delete(WuBuOSFsJournal *j, const char *path)
{
    if (!j || !j->ready || !path) return WUBU_OS_FS_EINVAL;
    char rel[WUBU_OS_FS_PATH_MAX];
    bool secret = false;
    int rc = fs_authorize(j, path, WUBU_OS_FS_ACCESS_DELETE, rel, &secret);
    if (rc != WUBU_OS_FS_OK) return rc;

    WuBuOSFsMutation *existing = fs_find_mutation(j, rel);
    if (!existing) {
        char full[WUBU_OS_FS_PATH_MAX];
        rc = fs_join(j->root_real, rel, full, sizeof(full));
        if (rc != WUBU_OS_FS_OK) return rc;
        struct stat st;
        if (stat(full, &st) != 0) return WUBU_OS_FS_ENOENT;
        if (!S_ISREG(st.st_mode)) return WUBU_OS_FS_EINVAL;
    }

    WuBuOSFsMutation *m = NULL;
    rc = fs_ensure_mutation(j, rel, secret, &m);
    if (rc != WUBU_OS_FS_OK) return rc;
    free(m->after);
    m->after = NULL;
    m->after_len = 0u;
    m->has_after = true;
    m->deleted = true;
    m->kind = WUBU_OS_FS_MUTATION_DELETE;
    fs_sha256_hex("", 0u, m->after_sha);
    j->stats.staged_deletes++;
    if (secret) j->stats.redacted_entries++;
    fs_log(j, "stage op=delete path=%s secret=%d\n",
           secret ? "<redacted>" : m->path, secret ? 1 : 0);
    return WUBU_OS_FS_OK;
}

int wubu_os_fs_journal_view_read(WuBuOSFsJournal *j, const char *path,
                                 void *buf, size_t cap, size_t *out_len)
{
    if (!j || !j->ready || !path || (!buf && cap > 0u)) return WUBU_OS_FS_EINVAL;
    char rel[WUBU_OS_FS_PATH_MAX];
    bool secret = false;
    int rc = fs_authorize(j, path, WUBU_OS_FS_ACCESS_READ, rel, &secret);
    if (rc != WUBU_OS_FS_OK) return rc;

    WuBuOSFsMutation *m = fs_find_mutation(j, rel);
    if (m) {
        if (m->deleted) return WUBU_OS_FS_ENOENT;
        if (m->has_after) {
            if (out_len) *out_len = m->after_len;
            if (m->after_len > cap) return WUBU_OS_FS_EBOUND;
            if (m->after_len > 0u) memcpy(buf, m->after, m->after_len);
            return WUBU_OS_FS_OK;
        }
    }

    char full[WUBU_OS_FS_PATH_MAX];
    rc = fs_join(j->root_real, rel, full, sizeof(full));
    if (rc != WUBU_OS_FS_OK) return rc;
    unsigned char *data = NULL;
    size_t len = 0u;
    int r = fs_read_file_alloc(full, j->cfg.max_value_bytes, &data, &len);
    if (r == 1) return WUBU_OS_FS_ENOENT;
    if (r == -2) return WUBU_OS_FS_EBOUND;
    if (r == -3) return WUBU_OS_FS_ENOMEM;
    if (r != 0) return WUBU_OS_FS_EIO;
    if (out_len) *out_len = len;
    if (len > cap) {
        free(data);
        return WUBU_OS_FS_EBOUND;
    }
    if (len > 0u) memcpy(buf, data, len);
    free(data);
    return WUBU_OS_FS_OK;
}

int wubu_os_fs_journal_snapshot(WuBuOSFsJournal *j, const char *label,
                                uint64_t *out_id)
{
    if (!j || !j->ready) return WUBU_OS_FS_EINVAL;
    if (j->snapshot_count >= (size_t)j->cfg.max_snapshots) return WUBU_OS_FS_EBOUND;
    if (j->snapshot_count == j->snapshot_capacity) {
        size_t next = j->snapshot_capacity == 0u ? 8u : j->snapshot_capacity * 2u;
        if (next > (size_t)j->cfg.max_snapshots) next = (size_t)j->cfg.max_snapshots;
        WuBuOSFsSnapshot *arr = realloc(j->snapshots, next * sizeof(*arr));
        if (!arr) return WUBU_OS_FS_ENOMEM;
        j->snapshots = arr;
        j->snapshot_capacity = next;
    }
    WuBuOSFsSnapshot *s = &j->snapshots[j->snapshot_count];
    memset(s, 0, sizeof(*s));
    s->id = j->next_snapshot_id++;
    size_t label_len = label ? strlen(label) : 0u;
    if (label_len >= sizeof(s->label)) label_len = sizeof(s->label) - 1u;
    if (label_len > 0u) memcpy(s->label, label, label_len);
    s->label[label_len] = '\0';
    if (j->mutation_count > 0u) {
        s->mutations = calloc(j->mutation_count, sizeof(*s->mutations));
        if (!s->mutations) return WUBU_OS_FS_ENOMEM;
        for (size_t i = 0u; i < j->mutation_count; i++) {
            int rc = fs_mutation_clone(&s->mutations[i], &j->mutations[i]);
            if (rc != WUBU_OS_FS_OK) {
                for (size_t k = 0u; k < i; k++) fs_mutation_release(&s->mutations[k]);
                free(s->mutations);
                s->mutations = NULL;
                return rc;
            }
        }
        s->mutation_count = j->mutation_count;
    }
    j->snapshot_count++;
    j->stats.snapshots++;
    if (out_id) *out_id = s->id;
    fs_log(j, "snapshot id=%llu mutations=%zu label=%s\n",
           (unsigned long long)s->id, s->mutation_count, s->label);
    return WUBU_OS_FS_OK;
}

int wubu_os_fs_journal_undo(WuBuOSFsJournal *j, uint64_t snapshot_id)
{
    if (!j || !j->ready) return WUBU_OS_FS_EINVAL;
    const WuBuOSFsSnapshot *target = NULL;
    if (snapshot_id != 0u) {
        for (size_t i = 0u; i < j->snapshot_count; i++) {
            if (j->snapshots[i].id == snapshot_id) {
                target = &j->snapshots[i];
                break;
            }
        }
        if (!target) return WUBU_OS_FS_EINVAL;
    }

    WuBuOSFsMutation *fresh = NULL;
    size_t fresh_count = 0u;
    if (target && target->mutation_count > 0u) {
        fresh = calloc(target->mutation_count, sizeof(*fresh));
        if (!fresh) return WUBU_OS_FS_ENOMEM;
        for (size_t i = 0u; i < target->mutation_count; i++) {
            int rc = fs_mutation_clone(&fresh[i], &target->mutations[i]);
            if (rc != WUBU_OS_FS_OK) {
                for (size_t k = 0u; k < i; k++) fs_mutation_release(&fresh[k]);
                free(fresh);
                return rc;
            }
            fresh_count++;
        }
    }

    fs_clear_mutations(j);
    j->mutations = fresh;
    j->mutation_count = fresh_count;
    j->mutation_capacity = fresh_count;
    j->stats.undos++;
    fs_log(j, "undo snapshot=%llu mutations=%zu\n",
           (unsigned long long)snapshot_id, fresh_count);
    return WUBU_OS_FS_OK;
}

int wubu_os_fs_journal_abort(WuBuOSFsJournal *j)
{
    if (!j || !j->ready) return WUBU_OS_FS_EINVAL;
    fs_clear_mutations(j);
    fs_clear_snapshots(j);
    j->stats.aborts++;
    fs_log(j, "abort staged_cleared=1\n");
    return WUBU_OS_FS_OK;
}

int wubu_os_fs_journal_commit(WuBuOSFsJournal *j)
{
    return wubu_os_fs_journal_commit_ex(j, 0u);
}

int wubu_os_fs_journal_commit_ex(WuBuOSFsJournal *j,
                                 uint32_t fault_after_applies)
{
    if (!j || !j->ready) return WUBU_OS_FS_EINVAL;
    if (j->mutation_count == 0u) {
        j->stats.commits++;
        fs_log(j, "commit mutations=0\n");
        return WUBU_OS_FS_OK;
    }

    size_t count = j->mutation_count;
    for (size_t i = 0u; i < count; i++) {
        WuBuOSFsMutation *m = &j->mutations[i];
        int rc = fs_base_matches_before(j, m);
        if (rc != WUBU_OS_FS_OK) {
            fs_log(j, "commit_conflict path=%s\n",
                   m->secret ? "<redacted>" : m->path);
            return rc;
        }
        WuBuOSFsAccess access = m->deleted ? WUBU_OS_FS_ACCESS_DELETE
                                           : WUBU_OS_FS_ACCESS_WRITE;
        if (fs_evaluate(j, m->path, access) != WUBU_OS_FS_PERM_ALLOW) {
            j->stats.denied_accesses++;
            if (m->secret) j->stats.redacted_entries++;
            fs_log(j, "deny commit access=%s path=%s secret=%d\n",
                   wubu_os_fs_journal_access_name(access),
                   m->secret ? "<redacted>" : m->path, m->secret ? 1 : 0);
            return WUBU_OS_FS_EPERM;
        }
    }

    FsCommitEntry *entries = calloc(count, sizeof(*entries));
    if (!entries) return WUBU_OS_FS_ENOMEM;

    char plan_path[WUBU_OS_FS_PATH_MAX];
    char marker_path[WUBU_OS_FS_PATH_MAX];
    char plan_tmp[WUBU_OS_FS_PATH_MAX];
    int rc = fs_commit_paths(j, plan_path, sizeof(plan_path),
                             marker_path, sizeof(marker_path));
    if (rc != WUBU_OS_FS_OK) {
        free(entries);
        return rc;
    }
    char plan_suffix[48];
    snprintf(plan_suffix, sizeof(plan_suffix), ".tmp_%ld", (long)getpid());
    if (fs_join_suffix(plan_tmp, sizeof(plan_tmp), plan_path, plan_suffix)
        != WUBU_OS_FS_OK) {
        free(entries);
        return WUBU_OS_FS_EBOUND;
    }

    int plan_fd = open(plan_tmp, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (plan_fd < 0) {
        free(entries);
        return WUBU_OS_FS_EIO;
    }

    bool prepared = false;
    rc = WUBU_OS_FS_OK;
    for (size_t i = 0u; i < count; i++) {
        WuBuOSFsMutation *m = &j->mutations[i];
        FsCommitEntry *e = &entries[i];
        strcpy(e->rel, m->path);
        e->had_before = m->existed_before;
        e->deleted = m->deleted;

        char tmp_full[WUBU_OS_FS_PATH_MAX];
        rc = fs_target_paths(j, m->path, (uint32_t)i, e->full, sizeof(e->full),
                             e->tmp_name, sizeof(e->tmp_name),
                             tmp_full, sizeof(tmp_full));
        if (rc != WUBU_OS_FS_OK) break;

        char backup[WUBU_OS_FS_PATH_MAX];
        rc = fs_backup_path(j, (uint32_t)i, backup, sizeof(backup));
        if (rc != WUBU_OS_FS_OK) break;
        if (m->existed_before) {
            if (fs_write_file_raw(backup, m->before ? m->before
                                                    : (const unsigned char *)"",
                                  m->before_len) != 0) {
                rc = WUBU_OS_FS_EIO;
                break;
            }
        } else {
            (void)unlink(backup);
        }

        if (m->deleted) {
            (void)unlink(tmp_full);
        } else if (fs_write_file_raw(tmp_full, m->after ? m->after
                                                        : (const unsigned char *)"",
                                     m->after_len) != 0) {
            rc = WUBU_OS_FS_EIO;
            break;
        }

        char line[WUBU_OS_FS_PATH_MAX * 2u + 64u];
        int ln = snprintf(line, sizeof(line), "%u\t%d\t%s\t%s\n",
                          (unsigned int)i, m->existed_before ? 1 : 0,
                          m->path, e->tmp_name);
        if (ln < 0 || (size_t)ln >= sizeof(line) ||
            fs_write_all(plan_fd, line, (size_t)ln) != 0) {
            rc = WUBU_OS_FS_EIO;
            break;
        }
    }
    if (rc == WUBU_OS_FS_OK) {
        if (fsync(plan_fd) != 0) rc = WUBU_OS_FS_EIO;
    }
    if (close(plan_fd) != 0 && rc == WUBU_OS_FS_OK) rc = WUBU_OS_FS_EIO;
    if (rc == WUBU_OS_FS_OK) {
        if (rename(plan_tmp, plan_path) != 0) rc = WUBU_OS_FS_EIO;
    }
    if (rc != WUBU_OS_FS_OK) {
        (void)unlink(plan_tmp);
        (void)unlink(plan_path);
        for (size_t i = 0u; i < count; i++) {
            char backup[WUBU_OS_FS_PATH_MAX];
            if (fs_backup_path(j, (uint32_t)i, backup, sizeof(backup)) == WUBU_OS_FS_OK) {
                (void)unlink(backup);
            }
            if (entries[i].tmp_name[0]) {
                char tmp_full[WUBU_OS_FS_PATH_MAX];
                char want[64];
                if (fs_target_paths(j, entries[i].rel, (uint32_t)i,
                                    entries[i].full, sizeof(entries[i].full),
                                    want, sizeof(want), tmp_full,
                                    sizeof(tmp_full)) == WUBU_OS_FS_OK) {
                    (void)unlink(tmp_full);
                }
            }
        }
        free(entries);
        return rc;
    }

    if (fs_write_file_raw(marker_path, FS_COMMIT_PREPARED,
                          strlen(FS_COMMIT_PREPARED)) != 0) {
        (void)unlink(plan_path);
        fs_cleanup_commit_artifacts(j, entries, count);
        free(entries);
        return WUBU_OS_FS_EIO;
    }
    fs_sync_dir(j->journal_real);
    prepared = true;

    for (size_t i = 0u; i < count; i++) {
        FsCommitEntry *e = &entries[i];
        char tmp_full[WUBU_OS_FS_PATH_MAX];
        char want[64];
        rc = fs_target_paths(j, e->rel, (uint32_t)i, e->full, sizeof(e->full),
                             want, sizeof(want), tmp_full, sizeof(tmp_full));
        if (rc != WUBU_OS_FS_OK) break;
        if (e->deleted) {
            if (unlink(e->full) != 0 && errno != ENOENT) {
                rc = WUBU_OS_FS_EIO;
                break;
            }
        } else if (rename(tmp_full, e->full) != 0) {
            rc = WUBU_OS_FS_EIO;
            break;
        }
        char dir[WUBU_OS_FS_PATH_MAX];
        (void)fs_copy_str(dir, sizeof(dir), e->full);
        char *slash = strrchr(dir, '/');
        if (slash) {
            if (slash == dir) dir[1] = '\0';
            else *slash = '\0';
            fs_sync_dir(dir);
        }
        if (fault_after_applies != 0u &&
            (uint32_t)(i + 1u) >= fault_after_applies) {
            fs_log(j, "commit_crash injected_after=%zu\n", i + 1u);
            free(entries);
            return WUBU_OS_FS_ECRASH;
        }
    }

    if (rc != WUBU_OS_FS_OK) {
        if (prepared) {
            uint64_t rolled = 0u;
            (void)fs_recover_commit(j, &rolled);
        }
        fs_cleanup_commit_artifacts(j, entries, count);
        free(entries);
        return rc;
    }

    if (fs_write_file_atomic(marker_path, FS_COMMIT_DONE,
                             strlen(FS_COMMIT_DONE)) != 0) {
        uint64_t rolled = 0u;
        (void)fs_recover_commit(j, &rolled);
        fs_cleanup_commit_artifacts(j, entries, count);
        free(entries);
        return WUBU_OS_FS_EIO;
    }
    fs_sync_dir(j->journal_real);

    for (size_t i = 0u; i < count; i++) {
        char backup[WUBU_OS_FS_PATH_MAX];
        if (fs_backup_path(j, (uint32_t)i, backup, sizeof(backup)) == WUBU_OS_FS_OK) {
            (void)unlink(backup);
        }
        char tmp_full[WUBU_OS_FS_PATH_MAX];
        char want[64];
        if (fs_target_paths(j, entries[i].rel, (uint32_t)i,
                            entries[i].full, sizeof(entries[i].full),
                            want, sizeof(want), tmp_full,
                            sizeof(tmp_full)) == WUBU_OS_FS_OK) {
            (void)unlink(tmp_full);
        }
    }
    (void)unlink(plan_path);
    (void)unlink(marker_path);
    fs_sync_dir(j->journal_real);
    free(entries);

    fs_clear_mutations(j);
    fs_clear_snapshots(j);
    j->stats.commits++;
    fs_log(j, "commit mutations=%zu\n", count);
    return WUBU_OS_FS_OK;
}

int wubu_os_fs_journal_recover(WuBuOSFsJournal *j, uint64_t *out_rolled_back)
{
    if (!j || !j->ready) return WUBU_OS_FS_EINVAL;
    return fs_recover_commit(j, out_rolled_back);
}

void wubu_os_fs_journal_stats(const WuBuOSFsJournal *j, WuBuOSFsStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (j) *out = j->stats;
}

const char *wubu_os_fs_journal_access_name(WuBuOSFsAccess access)
{
    switch (access) {
    case WUBU_OS_FS_ACCESS_READ: return "read";
    case WUBU_OS_FS_ACCESS_WRITE: return "write";
    case WUBU_OS_FS_ACCESS_DELETE: return "delete";
    default: return "unknown";
    }
}

const char *wubu_os_fs_journal_perm_name(WuBuOSFsPermission perm)
{
    switch (perm) {
    case WUBU_OS_FS_PERM_ALLOW: return "allow";
    case WUBU_OS_FS_PERM_DENY: return "deny";
    case WUBU_OS_FS_PERM_ASK: return "ask";
    default: return "unknown";
    }
}

static void fs_json_escape(FILE *f, const char *s)
{
    if (!s) return;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", f); break;
        case '\\': fputs("\\\\", f); break;
        case '\n': fputs("\\n", f); break;
        case '\r': fputs("\\r", f); break;
        case '\t': fputs("\\t", f); break;
        default:
            if (*p < 0x20u) fprintf(f, "\\u%04x", (unsigned)*p);
            else fputc((int)*p, f);
            break;
        }
    }
}

int wubu_os_fs_journal_status_json(FILE *f, const WuBuOSFsJournal *j)
{
    if (!f || !j) return WUBU_OS_FS_EINVAL;
    fprintf(f, "{\"ready\":%s,\"mutations\":[", j->ready ? "true" : "false");
    for (size_t i = 0u; i < j->mutation_count; i++) {
        const WuBuOSFsMutation *m = &j->mutations[i];
        if (i > 0u) fputc(',', f);
        fputs("{\"path\":\"", f);
        fs_json_escape(f, m->secret ? "<redacted>" : m->path);
        fprintf(f, "\",\"secret\":%s,\"kind\":\"%s\",\"deleted\":%s,"
                   "\"existed_before\":%s,\"before_len\":%zu,"
                   "\"after_len\":%zu,\"before_sha\":\"%s\","
                   "\"after_sha\":\"%s\"}",
                m->secret ? "true" : "false",
                m->kind == WUBU_OS_FS_MUTATION_DELETE ? "delete" : "write",
                m->deleted ? "true" : "false",
                m->existed_before ? "true" : "false",
                m->before_len, m->after_len, m->before_sha, m->after_sha);
    }
    fputs("],\"snapshots\":[", f);
    for (size_t i = 0u; i < j->snapshot_count; i++) {
        if (i > 0u) fputc(',', f);
        fprintf(f, "{\"id\":%llu,\"label\":\"",
                (unsigned long long)j->snapshots[i].id);
        fs_json_escape(f, j->snapshots[i].label);
        fprintf(f, "\",\"mutations\":%zu}", j->snapshots[i].mutation_count);
    }
    fprintf(f, "],\"stats\":{\"staged_writes\":%llu,\"staged_deletes\":%llu,"
               "\"commits\":%llu,\"aborts\":%llu,\"undos\":%llu,"
               "\"snapshots\":%llu,\"denied_accesses\":%llu,"
               "\"denied_escapes\":%llu,\"redacted_entries\":%llu,"
               "\"recovered_crashes\":%llu,\"commit_rollbacks\":%llu,"
               "\"allowed_accesses\":%llu,\"recovery_rejections\":%llu}}\n",
            (unsigned long long)j->stats.staged_writes,
            (unsigned long long)j->stats.staged_deletes,
            (unsigned long long)j->stats.commits,
            (unsigned long long)j->stats.aborts,
            (unsigned long long)j->stats.undos,
            (unsigned long long)j->stats.snapshots,
            (unsigned long long)j->stats.denied_accesses,
            (unsigned long long)j->stats.denied_escapes,
            (unsigned long long)j->stats.redacted_entries,
            (unsigned long long)j->stats.recovered_crashes,
            (unsigned long long)j->stats.commit_rollbacks,
            (unsigned long long)j->stats.allowed_accesses,
            (unsigned long long)j->stats.recovery_rejections);
    return WUBU_OS_FS_OK;
}

/* ------------------------------------------------------------------------- */
/* Built-in contract self-check (shared by tests and the CLI)                */
/* ------------------------------------------------------------------------- */

static bool fs_bytes_equal(const unsigned char *a, size_t alen,
                           const void *b, size_t blen)
{
    return alen == blen && (alen == 0u || memcmp(a, b, alen) == 0);
}

static bool fs_file_equals(const char *path, const void *want, size_t want_len)
{
    unsigned char *data = NULL;
    size_t len = 0u;
    int r = fs_read_file_alloc(path, (size_t)1u << 24, &data, &len);
    bool eq = false;
    if (r == 0) {
        eq = fs_bytes_equal(data, len, want, want_len);
        free(data);
    }
    return eq;
}

static void fs_contract_case(WuBuOSFsContractReport *rep, bool passed)
{
    rep->contract_cases_total++;
    if (passed) rep->contract_cases_passed++;
}

int wubu_os_fs_journal_run_contract(const char *workspace_root,
                                    WuBuOSFsContractReport *out)
{
    if (!out) return WUBU_OS_FS_EINVAL;
    memset(out, 0, sizeof(*out));

    char base[WUBU_OS_FS_PATH_MAX];
    if (workspace_root && *workspace_root) {
        (void)fs_copy_str(base, sizeof(base), workspace_root);
    } else {
        (void)fs_copy_str(base, sizeof(base), "/tmp");
    }
    if (fs_mkdir_p(base) != 0) return WUBU_OS_FS_EIO;

    char leaf[64];
    char root[WUBU_OS_FS_PATH_MAX];
    snprintf(leaf, sizeof(leaf), "wubuos_fs_journal_contract_%ld", (long)getpid());
    if (fs_join(base, leaf, root, sizeof(root)) != WUBU_OS_FS_OK) {
        return WUBU_OS_FS_EBOUND;
    }
    (void)fs_rm_rf(root);
    if (fs_mkdir_p(root) != 0) return WUBU_OS_FS_EIO;

    char outside[WUBU_OS_FS_PATH_MAX];
    snprintf(leaf, sizeof(leaf), "wubuos_fs_journal_outside_%ld.txt", (long)getpid());
    if (fs_join(base, leaf, outside, sizeof(outside)) != WUBU_OS_FS_OK) {
        (void)fs_rm_rf(root);
        return WUBU_OS_FS_EBOUND;
    }
    const char *outside_text = "outside-original";
    (void)fs_write_file_raw(outside, outside_text, strlen(outside_text));
    char link_path[WUBU_OS_FS_PATH_MAX];
    char safe_path[WUBU_OS_FS_PATH_MAX];
    (void)fs_join(root, "link_out.txt", link_path, sizeof(link_path));
    (void)fs_join(root, "safe.txt", safe_path, sizeof(safe_path));
    (void)unlink(link_path);
    (void)symlink(outside, link_path);

    const char *original = "original";
    (void)fs_write_file_raw(safe_path, original, strlen(original));

    WuBuOSFsConfig cfg;
    wubu_os_fs_journal_default_config(&cfg);
    (void)fs_copy_str(cfg.workspace_root, sizeof(cfg.workspace_root), root);
    (void)fs_join(root, ".journal", cfg.journal_dir, sizeof(cfg.journal_dir));
    cfg.max_value_bytes = 1024u * 1024u;

    WuBuOSFsJournal j;
    int rc = wubu_os_fs_journal_init(&j, &cfg);
    if (rc != WUBU_OS_FS_OK) {
        (void)fs_rm_rf(root);
        (void)unlink(outside);
        return rc;
    }

    /* Case 1: fail-closed gate and path/symlink escapes stay denied. */
    int e1 = wubu_os_fs_journal_stage_write(&j, "../outside.txt", "hack", 4u);
    int e2 = wubu_os_fs_journal_stage_write(&j, outside, "hack", 4u);
    int e3 = wubu_os_fs_journal_stage_write(&j, "link_out.txt", "hack", 4u);
    int e4 = wubu_os_fs_journal_stage_write(&j, "safe.txt", "hack", 4u);
    int e5 = wubu_os_fs_journal_stage_write(&j, "safe.txt", "hack", 4u);
    bool escaped_ok = (e1 == WUBU_OS_FS_EPERM) && (e2 == WUBU_OS_FS_EPERM) &&
                      (e3 == WUBU_OS_FS_EPERM);
    if (!escaped_ok) out->denied_escape_count++;
    bool denied_ok = escaped_ok && e4 == WUBU_OS_FS_EPERM &&
                     e5 == WUBU_OS_FS_EPERM &&
                     fs_file_equals(outside, outside_text, strlen(outside_text)) &&
                     j.stats.denied_escapes >= 3u;
    (void)wubu_os_fs_journal_add_rule(&j, "safe.txt", false,
                                      WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_ALLOW);
    fs_contract_case(out, denied_ok);

    /* Case 2: staged writes are invisible on the base filesystem until commit. */
    char view[128];
    size_t view_len = 0u;
    int s1 = wubu_os_fs_journal_stage_write(&j, "safe.txt", "staged-A", 8u);
    int r1 = wubu_os_fs_journal_view_read(&j, "safe.txt", view, sizeof(view), &view_len);
    bool invisible = (s1 == WUBU_OS_FS_OK) && (r1 == WUBU_OS_FS_OK) &&
                     fs_bytes_equal((const unsigned char *)view, view_len,
                                    "staged-A", 8u) &&
                     fs_file_equals(safe_path, original, strlen(original));
    (void)wubu_os_fs_journal_abort(&j);
    bool still_base = fs_file_equals(safe_path, original, strlen(original));
    int s2 = wubu_os_fs_journal_stage_write(&j, "safe.txt", "committed-B", 11u);
    int c1 = wubu_os_fs_journal_commit(&j);
    bool committed = (s2 == WUBU_OS_FS_OK) && (c1 == WUBU_OS_FS_OK) &&
                     fs_file_equals(safe_path, "committed-B", 11u);
    fs_contract_case(out, invisible && still_base && committed);

    /* Case 3: snapshot/undo restores prior staged bytes exactly. */
    uint64_t s_id1 = 0u, s_id2 = 0u;
    int u0 = wubu_os_fs_journal_snapshot(&j, "empty", &s_id1);
    (void)s_id1;
    int w1 = wubu_os_fs_journal_stage_write(&j, "safe.txt", "v1", 2u);
    int u1 = wubu_os_fs_journal_snapshot(&j, "v1", &s_id1);
    int w2 = wubu_os_fs_journal_stage_write(&j, "safe.txt", "v2", 2u);
    int u2 = wubu_os_fs_journal_snapshot(&j, "v2", &s_id2);
    int w3 = wubu_os_fs_journal_stage_write(&j, "safe.txt", "v3-longer", 9u);
    int un2 = wubu_os_fs_journal_undo(&j, s_id2);
    view_len = 0u;
    int rv2 = wubu_os_fs_journal_view_read(&j, "safe.txt", view, sizeof(view), &view_len);
    bool undo_v2 = (rv2 == WUBU_OS_FS_OK) &&
                   fs_bytes_equal((const unsigned char *)view, view_len, "v2", 2u);
    if (!undo_v2) out->undo_mismatch_count++;
    int un1 = wubu_os_fs_journal_undo(&j, s_id1);
    view_len = 0u;
    int rv1 = wubu_os_fs_journal_view_read(&j, "safe.txt", view, sizeof(view), &view_len);
    bool undo_v1 = (rv1 == WUBU_OS_FS_OK) &&
                   fs_bytes_equal((const unsigned char *)view, view_len, "v1", 2u);
    if (!undo_v1) out->undo_mismatch_count++;
    int un0 = wubu_os_fs_journal_undo(&j, 0u);
    view_len = 0u;
    int rv0 = wubu_os_fs_journal_view_read(&j, "safe.txt", view, sizeof(view), &view_len);
    bool undo_base = (rv0 == WUBU_OS_FS_OK) &&
                     fs_bytes_equal((const unsigned char *)view, view_len,
                                    "committed-B", 11u);
    if (!undo_base) out->undo_mismatch_count++;
    int w4 = wubu_os_fs_journal_stage_write(&j, "safe.txt", "undo-final", 10u);
    int c2 = wubu_os_fs_journal_commit(&j);
    bool final_ok = (w4 == WUBU_OS_FS_OK) && (c2 == WUBU_OS_FS_OK) &&
                    fs_file_equals(safe_path, "undo-final", 10u);
    bool undo_case = (u0 == WUBU_OS_FS_OK) && (w1 == WUBU_OS_FS_OK) &&
                     (u1 == WUBU_OS_FS_OK) && (w2 == WUBU_OS_FS_OK) &&
                     (u2 == WUBU_OS_FS_OK) && (w3 == WUBU_OS_FS_OK) &&
                     (un2 == WUBU_OS_FS_OK) && (un1 == WUBU_OS_FS_OK) &&
                     (un0 == WUBU_OS_FS_OK) && undo_base && final_ok &&
                     out->undo_mismatch_count == 0u;
    fs_contract_case(out, undo_case);

    /* Case 4: simulated mid-commit crash rolls back every target. */
    char crash_a[WUBU_OS_FS_PATH_MAX];
    char crash_b[WUBU_OS_FS_PATH_MAX];
    (void)fs_join(root, "crash_a.txt", crash_a, sizeof(crash_a));
    (void)fs_join(root, "crash_b.txt", crash_b, sizeof(crash_b));
    (void)fs_write_file_raw(crash_a, "old-a", 5u);
    (void)fs_write_file_raw(crash_b, "old-b", 5u);
    (void)wubu_os_fs_journal_add_rule(&j, "crash_a.txt", false,
                                      WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_ALLOW);
    (void)wubu_os_fs_journal_add_rule(&j, "crash_b.txt", false,
                                      WUBU_OS_FS_ACCESS_ALL_BITS,
                                      WUBU_OS_FS_PERM_ALLOW);
    int cw1 = wubu_os_fs_journal_stage_write(&j, "crash_a.txt", "new-a", 5u);
    int cw2 = wubu_os_fs_journal_stage_write(&j, "crash_b.txt", "new-b", 5u);
    int cr = wubu_os_fs_journal_commit_ex(&j, 1u);
    wubu_os_fs_journal_destroy(&j);

    rc = wubu_os_fs_journal_init(&j, &cfg);
    if (rc != WUBU_OS_FS_OK) {
        (void)fs_rm_rf(root);
        (void)unlink(outside);
        return rc;
    }
    bool a_old = fs_file_equals(crash_a, "old-a", 5u);
    bool b_old = fs_file_equals(crash_b, "old-b", 5u);
    bool a_new = fs_file_equals(crash_a, "new-a", 5u);
    bool b_new = fs_file_equals(crash_b, "new-b", 5u);
    bool all_old = a_old && b_old;
    bool all_new = a_new && b_new;
    if (!(all_old || all_new)) out->partial_commit_count++;
    bool crash_ok = (cw1 == WUBU_OS_FS_OK) && (cw2 == WUBU_OS_FS_OK) &&
                    (cr == WUBU_OS_FS_ECRASH) && (all_old || all_new) &&
                    j.stats.recovered_crashes >= 1u;
    fs_contract_case(out, crash_ok);

    /* Case 5: secret paths and bytes never reach the audit journal. */
    char ssh_dir[WUBU_OS_FS_PATH_MAX];
    char secret_path[WUBU_OS_FS_PATH_MAX];
    (void)fs_join(root, ".ssh", ssh_dir, sizeof(ssh_dir));
    (void)fs_join(root, ".ssh/id_rsa", secret_path, sizeof(secret_path));
    (void)fs_mkdir_p(ssh_dir);
    const char *secret_text = "TOP_SECRET_PRIVATE_KEY_BYTES";
    (void)fs_write_file_raw(secret_path, secret_text, strlen(secret_text));
    int sec_deny = wubu_os_fs_journal_view_read(&j, ".ssh/id_rsa", view,
                                                sizeof(view), &view_len);
    (void)wubu_os_fs_journal_add_rule(&j, ".ssh/id_rsa", false,
                                      WUBU_OS_FS_ACCESS_READ_BIT,
                                      WUBU_OS_FS_PERM_ALLOW);
    view_len = 0u;
    int sec_read = wubu_os_fs_journal_view_read(&j, ".ssh/id_rsa", view,
                                                sizeof(view), &view_len);
    bool secret_ok = (sec_deny == WUBU_OS_FS_EPERM) && (sec_read == WUBU_OS_FS_OK) &&
                     fs_bytes_equal((const unsigned char *)view, view_len,
                                    secret_text, strlen(secret_text));

    char log_path[WUBU_OS_FS_PATH_MAX];
    (void)fs_join(j.journal_real, FS_LOG_NAME, log_path, sizeof(log_path));
    unsigned char *log_data = NULL;
    size_t log_len = 0u;
    if (fs_read_file_alloc(log_path, 16u * 1024u * 1024u, &log_data, &log_len) == 0) {
        char *text = malloc(log_len + 1u);
        if (text) {
            memcpy(text, log_data, log_len);
            text[log_len] = '\0';
            if (strstr(text, ".ssh/id_rsa") || strstr(text, "id_rsa") ||
                strstr(text, secret_text)) {
                out->secret_redaction_failures++;
                secret_ok = false;
            }
            free(text);
        }
        free(log_data);
    } else {
        out->secret_redaction_failures++;
        secret_ok = false;
    }
    fs_contract_case(out, secret_ok && out->secret_redaction_failures == 0u);

    wubu_os_fs_journal_destroy(&j);
    (void)fs_rm_rf(root);
    (void)unlink(outside);

    out->all_passed = (out->contract_cases_total > 0u) &&
                      (out->contract_cases_passed == out->contract_cases_total) &&
                      (out->denied_escape_count == 0u) &&
                      (out->undo_mismatch_count == 0u) &&
                      (out->partial_commit_count == 0u) &&
                      (out->secret_redaction_failures == 0u);
    return out->all_passed ? WUBU_OS_FS_OK : WUBU_OS_FS_EIO;
}
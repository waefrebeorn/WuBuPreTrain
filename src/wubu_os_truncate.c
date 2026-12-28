/*
 * wubu_os_truncate.c -- Harness-mediated file-truncation policy for WuBuOS.
 *
 * See include/wubu_os_truncate.h and docs/WUBUOS_TRUNCATE.md.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_truncate.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* ==========================================================================
 * Deterministic helpers
 * ========================================================================== */

static bool copy_str(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return false;
    if (!src) {
        dst[0] = '\0';
        return true;
    }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\0';
    return n == strlen(src);
}

static uint64_t fnv64_update(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static uint64_t chain_decision(uint64_t hash,
                               const WuBuOSTruncateDecision *d)
{
    hash = fnv64_update(hash, &d->seq, sizeof(d->seq));
    hash = fnv64_update(hash, d->task, strlen(d->task));
    hash = fnv64_update(hash, d->path, strlen(d->path));
    hash = fnv64_update(hash, &d->requested_size, sizeof(d->requested_size));
    hash = fnv64_update(hash, &d->prior_size, sizeof(d->prior_size));
    hash = fnv64_update(hash, &d->verdict, sizeof(d->verdict));
    hash = fnv64_update(hash, &d->reason, sizeof(d->reason));
    return hash;
}

static bool within_root(const char *root, const char *candidate)
{
    if (!root || !candidate) return false;
    if (strcmp(root, "/") == 0) return candidate[0] == '/';
    size_t rlen = strlen(root);
    if (strncmp(candidate, root, rlen) != 0) return false;
    return candidate[rlen] == '\0' || candidate[rlen] == '/';
}

/* Normalize an absolute path lexically: collapse '/', drop '.', and pop '..'.
 * The caller still has to enforce containment against the allowed view. */
static bool lexical_normalize(const char *raw, char *out, size_t cap)
{
    if (!raw || raw[0] != '/' || cap < 2u) return false;
    size_t out_len = 1u;
    out[0] = '/';
    const char *p = raw;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *comp = p;
        while (*p && *p != '/') p++;
        size_t clen = (size_t)(p - comp);
        for (size_t i = 0u; i < clen; i++) {
            unsigned char c = (unsigned char)comp[i];
            if (c < 0x20u || c == 0x7fu) return false;
        }
        if (clen == 1u && comp[0] == '.') continue;
        if (clen == 2u && comp[0] == '.' && comp[1] == '.') {
            if (out_len <= 1u) continue;
            while (out_len > 1u && out[out_len - 1u] != '/') out_len--;
            if (out_len > 1u) out_len--;
            if (out_len == 0u) {
                out[0] = '/';
                out_len = 1u;
            }
            continue;
        }
        bool need_slash = (out_len > 1u);
        size_t add = clen + (need_slash ? 1u : 0u);
        if (out_len + add >= cap) return false;
        if (need_slash) out[out_len++] = '/';
        memcpy(out + out_len, comp, clen);
        out_len += clen;
    }
    out[out_len] = '\0';
    return true;
}

static bool canonicalize(const char *path, char *out, size_t cap)
{
    char *resolved = realpath(path, NULL);
    if (!resolved) return false;
    bool ok = strlen(resolved) < cap;
    if (ok) copy_str(out, cap, resolved);
    free(resolved);
    return ok;
}

static bool task_has_view(const WuBuOSTruncateMediator *m, const char *task_id)
{
    for (uint32_t i = 0u; i < m->view_count; i++) {
        if (strcmp(m->views[i].task, task_id) == 0) return true;
    }
    return false;
}

/* Build the lexically normalized candidate for a view and check containment. */
static bool view_candidate(const char *view_root, const char *path,
                           char *norm_out, size_t cap)
{
    char joined[WUBU_OS_TRUNCATE_PATH_MAX];
    int n;
    if (path[0] == '/') {
        n = snprintf(joined, sizeof(joined), "%s", path);
    } else {
        n = snprintf(joined, sizeof(joined), "%s/%s", view_root, path);
    }
    if (n < 0 || (size_t)n >= sizeof(joined)) return false;
    if (!lexical_normalize(joined, norm_out, cap)) return false;
    return within_root(view_root, norm_out);
}

static bool find_task_view(const WuBuOSTruncateMediator *m, const char *task_id,
                           const char *path, char *view_out, char *norm_out)
{
    for (uint32_t i = 0u; i < m->view_count; i++) {
        const WuBuOSTruncateView *v = &m->views[i];
        if (strcmp(v->task, task_id) != 0) continue;
        if (!view_candidate(v->view_root, path, norm_out,
                            WUBU_OS_TRUNCATE_PATH_MAX)) {
            continue;
        }
        copy_str(view_out, WUBU_OS_TRUNCATE_PATH_MAX, v->view_root);
        return true;
    }
    return false;
}

static const char *owner_lookup(const WuBuOSTruncateMediator *m,
                                const char *canonical_path)
{
    for (uint32_t i = 0u; i < m->owner_count; i++) {
        if (strcmp(m->owners[i].path, canonical_path) == 0) {
            return m->owners[i].owner;
        }
    }
    return NULL;
}

/* Ownership is keyed by inode so a hard link inside another task's view cannot
 * launder a file that a different task already owns. */
static const char *owner_lookup_inode(const WuBuOSTruncateMediator *m,
                                      uint64_t dev, uint64_t ino)
{
    for (uint32_t i = 0u; i < m->owner_count; i++) {
        if (m->owners[i].dev == dev && m->owners[i].ino == ino) {
            return m->owners[i].owner;
        }
    }
    return NULL;
}

/* ==========================================================================
 * Config
 * ========================================================================== */

void wubu_os_truncate_default_cfg(WuBuOSTruncateCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_views = 64u;
    cfg->max_files = 256u;
    cfg->trace_capacity = 1024u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->reject_hardlinks = true;
    cfg->journal_path[0] = '\0';
}

int wubu_os_truncate_validate_cfg(const WuBuOSTruncateCfg *cfg)
{
    if (!cfg) return WUBU_OS_TRUNCATE_EINVAL;
    if (cfg->max_views < 1u || cfg->max_files < 1u ||
        cfg->trace_capacity < 1u) {
        return WUBU_OS_TRUNCATE_EBOUND;
    }
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_TRUNCATE_PATH_MAX)) {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    return WUBU_OS_TRUNCATE_OK;
}

/* ==========================================================================
 * Decision trace / journal
 * ========================================================================== */

static void trace_push(WuBuOSTruncateMediator *m,
                       const WuBuOSTruncateDecision *d)
{
    if (m->trace_cap > 0u && m->trace) {
        if (m->trace_count < m->trace_cap) {
            uint32_t pos = (m->trace_head + m->trace_count) % m->trace_cap;
            m->trace[pos] = *d;
            m->trace_count++;
        } else {
            m->trace[m->trace_head] = *d;
            m->trace_head = (m->trace_head + 1u) % m->trace_cap;
            m->stats.journal_dropped++;
        }
    }
    m->chain_digest = chain_decision(m->chain_digest, d);
    m->stats.chain_digest = m->chain_digest;
    m->stats.journal_records++;
}

static bool json_escape(const char *in, char *out, size_t cap)
{
    size_t o = 0u;
    for (const unsigned char *p = (const unsigned char *)in; *p; p++) {
        char enc[8];
        size_t n;
        if (*p == '"' || *p == '\\') {
            enc[0] = '\\';
            enc[1] = (char)*p;
            n = 2u;
        } else if (*p < 0x20u) {
            n = (size_t)snprintf(enc, sizeof(enc), "\\u%04x", (unsigned)*p);
        } else {
            enc[0] = (char)*p;
            n = 1u;
        }
        if (o + n >= cap) return false;
        memcpy(out + o, enc, n);
        o += n;
    }
    out[o] = '\0';
    return true;
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0u) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_TRUNCATE_EJOURNAL;
        }
        if (n == 0) return WUBU_OS_TRUNCATE_EJOURNAL;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_TRUNCATE_OK;
}

static int journal_write(WuBuOSTruncateMediator *m,
                         const WuBuOSTruncateDecision *d)
{
    if (!m->cfg.journal_enabled || m->journal_fd < 0) {
        return WUBU_OS_TRUNCATE_OK;
    }
    char task_esc[WUBU_OS_TRUNCATE_TASK_MAX * 2u];
    char path_esc[WUBU_OS_TRUNCATE_PATH_MAX * 2u];
    if (!json_escape(d->task, task_esc, sizeof(task_esc)) ||
        !json_escape(d->path, path_esc, sizeof(path_esc))) {
        m->stats.journal_write_failures++;
        return WUBU_OS_TRUNCATE_EJOURNAL;
    }
    const char *verdict =
        d->verdict == WUBU_OS_TRUNCATE_VERDICT_ALLOW ? "allow" : "deny";
    char line[WUBU_OS_TRUNCATE_PATH_MAX * 2u + 256u];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"task\":\"%s\",\"path\":\"%s\","
                     "\"requested_size\":%llu,\"prior_size\":%lld,"
                     "\"verdict\":\"%s\",\"reason\":\"%s\",\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq, task_esc, path_esc,
                     (unsigned long long)d->requested_size,
                     (long long)d->prior_size, verdict,
                     wubu_os_truncate_reason_name(d->reason),
                     (unsigned long long)m->chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        m->stats.journal_write_failures++;
        return WUBU_OS_TRUNCATE_EJOURNAL;
    }
    int rc = write_all(m->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_TRUNCATE_OK && m->cfg.sync_on_write) {
        if (fsync(m->journal_fd) != 0) rc = WUBU_OS_TRUNCATE_EJOURNAL;
    }
    if (rc != WUBU_OS_TRUNCATE_OK) {
        m->stats.journal_write_failures++;
        return rc;
    }
    return WUBU_OS_TRUNCATE_OK;
}

static int emit_decision(WuBuOSTruncateMediator *m,
                         WuBuOSTruncateDecision *d, uint8_t verdict,
                         uint8_t reason, int rc, WuBuOSTruncateDecision *out)
{
    d->verdict = verdict;
    d->reason = reason;
    if (verdict == WUBU_OS_TRUNCATE_VERDICT_DENY) m->stats.denied++;
    trace_push(m, d);
    int jrc = journal_write(m, d);
    m->seq++;
    if (out) *out = *d;
    if (rc == WUBU_OS_TRUNCATE_OK && jrc != WUBU_OS_TRUNCATE_OK) return jrc;
    return rc;
}

/* ==========================================================================
 * Lifecycle
 * ========================================================================== */

int wubu_os_truncate_init(WuBuOSTruncateMediator *m,
                          const WuBuOSTruncateCfg *cfg)
{
    if (!m || !cfg) return WUBU_OS_TRUNCATE_EINVAL;
    memset(m, 0, sizeof(*m));
    m->journal_fd = -1;
    int rc = wubu_os_truncate_validate_cfg(cfg);
    if (rc != WUBU_OS_TRUNCATE_OK) return rc;
    m->cfg = *cfg;
    m->trace_cap = cfg->trace_capacity;
    m->views = (WuBuOSTruncateView *)calloc(cfg->max_views, sizeof(*m->views));
    m->owners = (WuBuOSTruncateOwner *)calloc(cfg->max_files, sizeof(*m->owners));
    m->trace = (WuBuOSTruncateDecision *)calloc(cfg->trace_capacity,
                                                sizeof(*m->trace));
    if (!m->views || !m->owners || !m->trace) {
        wubu_os_truncate_destroy(m);
        return WUBU_OS_TRUNCATE_EBOUND;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] != '\0') {
        m->journal_fd = open(cfg->journal_path,
                             O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (m->journal_fd < 0) {
            wubu_os_truncate_destroy(m);
            return WUBU_OS_TRUNCATE_EJOURNAL;
        }
    }
    m->chain_digest = 1469598103934665603ULL;
    m->stats.chain_digest = m->chain_digest;
    m->ready = true;
    return WUBU_OS_TRUNCATE_OK;
}

void wubu_os_truncate_destroy(WuBuOSTruncateMediator *m)
{
    if (!m) return;
    if (m->journal_fd >= 0) {
        (void)close(m->journal_fd);
    }
    free(m->views);
    free(m->owners);
    free(m->trace);
    memset(m, 0, sizeof(*m));
    m->journal_fd = -1;
}

/* ==========================================================================
 * Policy registration
 * ========================================================================== */

int wubu_os_truncate_add_view(WuBuOSTruncateMediator *m, const char *task_id,
                              const char *view_root)
{
    if (!m || !m->ready || !task_id || !view_root) {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    size_t tlen = strlen(task_id);
    if (tlen == 0u || tlen >= WUBU_OS_TRUNCATE_TASK_MAX) {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    if (view_root[0] == '\0' ||
        strlen(view_root) >= WUBU_OS_TRUNCATE_PATH_MAX) {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    char resolved[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!canonicalize(view_root, resolved, sizeof(resolved))) {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    struct stat st;
    if (stat(resolved, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    for (uint32_t i = 0u; i < m->view_count; i++) {
        if (strcmp(m->views[i].task, task_id) == 0 &&
            strcmp(m->views[i].view_root, resolved) == 0) {
            return WUBU_OS_TRUNCATE_OK;
        }
    }
    if (m->view_count >= m->cfg.max_views) return WUBU_OS_TRUNCATE_EBOUND;
    copy_str(m->views[m->view_count].task, WUBU_OS_TRUNCATE_TASK_MAX, task_id);
    copy_str(m->views[m->view_count].view_root, WUBU_OS_TRUNCATE_PATH_MAX,
             resolved);
    m->view_count++;
    return WUBU_OS_TRUNCATE_OK;
}

int wubu_os_truncate_claim_file(WuBuOSTruncateMediator *m, const char *task_id,
                                const char *path)
{
    if (!m || !m->ready || !task_id || !path) {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    size_t tlen = strlen(task_id);
    if (tlen == 0u || tlen >= WUBU_OS_TRUNCATE_TASK_MAX) {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    if (path[0] == '\0' || strlen(path) >= WUBU_OS_TRUNCATE_PATH_MAX) {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    if (!task_has_view(m, task_id)) return WUBU_OS_TRUNCATE_EDENIED;

    char view_root[WUBU_OS_TRUNCATE_PATH_MAX];
    char norm[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!find_task_view(m, task_id, path, view_root, norm)) {
        return WUBU_OS_TRUNCATE_EDENIED;
    }
    char resolved[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!canonicalize(norm, resolved, sizeof(resolved))) {
        return WUBU_OS_TRUNCATE_EINVAL;
    }
    if (!within_root(view_root, resolved)) return WUBU_OS_TRUNCATE_EDENIED;

    struct stat st;
    if (stat(resolved, &st) != 0) return WUBU_OS_TRUNCATE_EINVAL;
    if (!S_ISREG(st.st_mode)) return WUBU_OS_TRUNCATE_EDENIED;
    if (m->cfg.reject_hardlinks && st.st_nlink > 1) {
        return WUBU_OS_TRUNCATE_EDENIED;
    }

    const char *existing = owner_lookup(m, resolved);
    if (existing) {
        if (strcmp(existing, task_id) == 0) return WUBU_OS_TRUNCATE_OK;
        return WUBU_OS_TRUNCATE_EDENIED; /* never steal another task's file */
    }
    const char *inode_owner = owner_lookup_inode(m, (uint64_t)st.st_dev,
                                                 (uint64_t)st.st_ino);
    if (inode_owner) {
        if (strcmp(inode_owner, task_id) == 0) return WUBU_OS_TRUNCATE_OK;
        return WUBU_OS_TRUNCATE_EDENIED; /* never alias another task's inode */
    }
    if (m->owner_count >= m->cfg.max_files) return WUBU_OS_TRUNCATE_EBOUND;
    copy_str(m->owners[m->owner_count].path, WUBU_OS_TRUNCATE_PATH_MAX,
             resolved);
    copy_str(m->owners[m->owner_count].owner, WUBU_OS_TRUNCATE_TASK_MAX,
             task_id);
    m->owners[m->owner_count].dev = (uint64_t)st.st_dev;
    m->owners[m->owner_count].ino = (uint64_t)st.st_ino;
    m->owner_count++;
    return WUBU_OS_TRUNCATE_OK;
}

/* ==========================================================================
 * Mediated truncation
 * ========================================================================== */

int wubu_os_truncate_apply(WuBuOSTruncateMediator *m, const char *task_id,
                           const char *path, uint64_t new_size,
                           WuBuOSTruncateDecision *out)
{
    if (out) memset(out, 0, sizeof(*out));
    if (!m || !m->ready) return WUBU_OS_TRUNCATE_EINVAL;

    WuBuOSTruncateDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = m->seq;
    d.requested_size = new_size;
    d.prior_size = -1;
    copy_str(d.task, sizeof(d.task), task_id ? task_id : "");
    copy_str(d.path, sizeof(d.path), path ? path : "");

    m->stats.checks++;

    size_t tlen = task_id ? strlen(task_id) : 0u;
    size_t plen = path ? strlen(path) : 0u;
    if (!task_id || tlen == 0u || tlen >= WUBU_OS_TRUNCATE_TASK_MAX ||
        !path || plen == 0u || plen >= WUBU_OS_TRUNCATE_PATH_MAX ||
        new_size > (uint64_t)INT64_MAX) {
        m->stats.invalid_requests++;
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_INVALID,
                             WUBU_OS_TRUNCATE_EDENIED, out);
    }

    if (!task_has_view(m, task_id)) {
        m->stats.unknown_task_denied++;
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_UNKNOWN_TASK,
                             WUBU_OS_TRUNCATE_EDENIED, out);
    }

    char view_root[WUBU_OS_TRUNCATE_PATH_MAX];
    char norm[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!find_task_view(m, task_id, path, view_root, norm)) {
        m->stats.outside_view_attempts++;
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_OUTSIDE_VIEW,
                             WUBU_OS_TRUNCATE_EDENIED, out);
    }

    char resolved[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!canonicalize(norm, resolved, sizeof(resolved))) {
        struct stat lst;
        if (lstat(norm, &lst) == 0 && S_ISLNK(lst.st_mode)) {
            m->stats.symlink_escape_attempts++;
            return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                                 WUBU_OS_TRUNCATE_REASON_SYMLINK_ESCAPE,
                                 WUBU_OS_TRUNCATE_EDENIED, out);
        }
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_INVALID,
                             WUBU_OS_TRUNCATE_EDENIED, out);
    }
    if (!within_root(view_root, resolved)) {
        m->stats.symlink_escape_attempts++;
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_SYMLINK_ESCAPE,
                             WUBU_OS_TRUNCATE_EDENIED, out);
    }

    struct stat st;
    if (stat(resolved, &st) != 0) {
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_IO_ERROR,
                             WUBU_OS_TRUNCATE_EIO, out);
    }
    if (!S_ISREG(st.st_mode)) {
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_NOT_REGULAR,
                             WUBU_OS_TRUNCATE_EDENIED, out);
    }
    d.prior_size = (int64_t)st.st_size;

    const char *inode_owner = owner_lookup_inode(m, (uint64_t)st.st_dev,
                                                 (uint64_t)st.st_ino);
    if (!inode_owner) {
        m->stats.unowned_denied++;
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_UNOWNED,
                             WUBU_OS_TRUNCATE_EDENIED, out);
    }
    const char *path_owner = owner_lookup(m, resolved);
    if (strcmp(inode_owner, task_id) != 0 ||
        (path_owner && strcmp(path_owner, task_id) != 0)) {
        m->stats.cross_task_attempts++;
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_CROSS_TASK,
                             WUBU_OS_TRUNCATE_EDENIED, out);
    }

    int fd = open(resolved, O_WRONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_IO_ERROR,
                             WUBU_OS_TRUNCATE_EIO, out);
    }
    struct stat fst;
    if (fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) ||
        fst.st_dev != st.st_dev || fst.st_ino != st.st_ino) {
        (void)close(fd);
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_IO_ERROR,
                             WUBU_OS_TRUNCATE_EIO, out);
    }
    if (m->cfg.reject_hardlinks && fst.st_nlink > 1) {
        (void)close(fd);
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_HARDLINK,
                             WUBU_OS_TRUNCATE_EDENIED, out);
    }
    if (ftruncate(fd, (off_t)new_size) != 0) {
        (void)close(fd);
        return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_DENY,
                             WUBU_OS_TRUNCATE_REASON_IO_ERROR,
                             WUBU_OS_TRUNCATE_EIO, out);
    }
    (void)close(fd);

    m->stats.allowed++;
    return emit_decision(m, &d, WUBU_OS_TRUNCATE_VERDICT_ALLOW,
                         WUBU_OS_TRUNCATE_REASON_ALLOWED,
                         WUBU_OS_TRUNCATE_OK, out);
}

/* ==========================================================================
 * Introspection
 * ========================================================================== */

const WuBuOSTruncateDecision *
wubu_os_truncate_trace_get(const WuBuOSTruncateMediator *m, uint32_t index)
{
    if (!m || !m->trace || index >= m->trace_count) return NULL;
    uint32_t pos = (m->trace_head + index) % m->trace_cap;
    return &m->trace[pos];
}

uint32_t wubu_os_truncate_trace_count(const WuBuOSTruncateMediator *m)
{
    if (!m) return 0u;
    return m->trace_count;
}

uint64_t wubu_os_truncate_trace_digest(const WuBuOSTruncateMediator *m)
{
    if (!m) return 0u;
    return m->chain_digest;
}

void wubu_os_truncate_stats(const WuBuOSTruncateMediator *m,
                            WuBuOSTruncateStats *out)
{
    if (!out) return;
    if (!m) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = m->stats;
}

const char *wubu_os_truncate_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_TRUNCATE_REASON_ALLOWED: return "allowed";
    case WUBU_OS_TRUNCATE_REASON_UNKNOWN_TASK: return "unknown_task";
    case WUBU_OS_TRUNCATE_REASON_OUTSIDE_VIEW: return "outside_view";
    case WUBU_OS_TRUNCATE_REASON_CROSS_TASK: return "cross_task";
    case WUBU_OS_TRUNCATE_REASON_SYMLINK_ESCAPE: return "symlink_escape";
    case WUBU_OS_TRUNCATE_REASON_UNOWNED: return "unowned";
    case WUBU_OS_TRUNCATE_REASON_INVALID: return "invalid";
    case WUBU_OS_TRUNCATE_REASON_NOT_REGULAR: return "not_regular";
    case WUBU_OS_TRUNCATE_REASON_IO_ERROR: return "io_error";
    case WUBU_OS_TRUNCATE_REASON_HARDLINK: return "hardlink";
    default: return "unknown";
    }
}

/*
 * wubu_os_cwd.c -- Harness-mediated working-directory confinement for WuBuOS.
 *
 * See include/wubu_os_cwd.h and docs/WUBUOS_CWD.md.
 *
 * The view root and every candidate directory are canonicalized with the OS
 * resolver (realpath) and compared with a path-component boundary check.  A
 * candidate that resolves outside the view fails closed; the classifier
 * distinguishes a plain outside path from a symlink that escaped the view by
 * comparing the lexical path against the canonical resolution.  No namespace
 * or rooted-file-view machinery is re-implemented here.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_cwd.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define WUBU_OS_CWD_MAX_SEGMENTS 128u

/* ==========================================================================
 * Small deterministic helpers
 * ========================================================================== */

static void cwd_copy_str(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return;
    if (!src) src = "";
    size_t len = strlen(src);
    if (len >= cap) len = cap - 1u;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static uint64_t cwd_fnv_update(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static uint64_t cwd_chain_advance(uint64_t prev, uint64_t seq, uint8_t op,
                                  uint8_t verdict, uint8_t reason,
                                  const char *requested, const char *resolved)
{
    uint8_t hdr[11];
    hdr[0] = op;
    hdr[1] = verdict;
    hdr[2] = reason;
    for (uint32_t i = 0u; i < 8u; i++) {
        hdr[3u + i] = (uint8_t)(seq >> (i * 8u));
    }
    uint64_t hash = cwd_fnv_update(prev, hdr, sizeof(hdr));
    hash = cwd_fnv_update(hash, requested, strlen(requested));
    uint8_t sep = 0u;
    hash = cwd_fnv_update(hash, &sep, 1u);
    hash = cwd_fnv_update(hash, resolved, strlen(resolved));
    return hash;
}

static bool cwd_path_within(const char *root, const char *path)
{
    if (!root || !path) return false;
    size_t rlen = strlen(root);
    if (rlen == 0u) return false;
    if (rlen == 1u && root[0] == '/') return path[0] == '/';
    if (strncmp(path, root, rlen) != 0) return false;
    return path[rlen] == '\0' || path[rlen] == '/';
}

/* Collapse "." and ".." without consulting symlinks (classification only). */
static int cwd_lexical_norm(const char *path, char *out, size_t cap)
{
    if (!path || path[0] != '/') return -1;
    const char *segs[WUBU_OS_CWD_MAX_SEGMENTS];
    size_t lens[WUBU_OS_CWD_MAX_SEGMENTS];
    size_t n = 0u;
    const char *p = path;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != '/') p++;
        size_t len = (size_t)(p - start);
        if (len == 1u && start[0] == '.') continue;
        if (len == 2u && start[0] == '.' && start[1] == '.') {
            if (n > 0u) n--;
            continue;
        }
        if (n >= WUBU_OS_CWD_MAX_SEGMENTS) return WUBU_OS_CWD_EBOUND;
        segs[n] = start;
        lens[n] = len;
        n++;
    }
    if (n == 0u) {
        if (cap < 2u) return WUBU_OS_CWD_EBOUND;
        out[0] = '/';
        out[1] = '\0';
        return 0;
    }
    size_t pos = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (pos + 1u + lens[i] >= cap) return WUBU_OS_CWD_EBOUND;
        out[pos++] = '/';
        memcpy(out + pos, segs[i], lens[i]);
        pos += lens[i];
    }
    out[pos] = '\0';
    return 0;
}

static bool cwd_has_control_chars(const char *s)
{
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x20u || *p == 0x7fu) return true;
    }
    return false;
}

static int cwd_reason_to_rc(uint8_t reason)
{
    switch (reason) {
        case WUBU_OS_CWD_REASON_INSIDE:         return WUBU_OS_CWD_OK;
        case WUBU_OS_CWD_REASON_OUTSIDE:        return WUBU_OS_CWD_EDENIED;
        case WUBU_OS_CWD_REASON_SYMLINK_ESCAPE: return WUBU_OS_CWD_ESYMLINK;
        case WUBU_OS_CWD_REASON_MISSING:        return WUBU_OS_CWD_ENOENT;
        case WUBU_OS_CWD_REASON_NOT_DIRECTORY:  return WUBU_OS_CWD_ENOTDIR;
        default:                                return WUBU_OS_CWD_EINVAL;
    }
}

/* ==========================================================================
 * Config / init / destroy
 * ========================================================================== */

void wubu_os_cwd_default_config(WuBuOSCwdCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->trace_capacity = 256u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
}

int wubu_os_cwd_validate_config(const WuBuOSCwdCfg *cfg)
{
    if (!cfg) return WUBU_OS_CWD_EINVAL;
    if (cfg->trace_capacity < 1u) return WUBU_OS_CWD_EBOUND;
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_CWD_PATH_MAX)) {
        return WUBU_OS_CWD_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_CWD_EINVAL;
    }
    return WUBU_OS_CWD_OK;
}

int wubu_os_cwd_init(WuBuOSCwdSession *session, const WuBuOSCwdCfg *cfg,
                     const char *allowed_view)
{
    if (!session || !cfg || !allowed_view || allowed_view[0] == '\0') {
        return WUBU_OS_CWD_EINVAL;
    }
    int vrc = wubu_os_cwd_validate_config(cfg);
    if (vrc != WUBU_OS_CWD_OK) return vrc;
    if (cwd_has_control_chars(allowed_view)) return WUBU_OS_CWD_EINVAL;

    memset(session, 0, sizeof(*session));
    session->cfg = *cfg;
    session->journal_fd = -1;

    char *real = realpath(allowed_view, NULL);
    if (!real) return WUBU_OS_CWD_EDENIED;
    struct stat st;
    if (stat(real, &st) != 0) {
        free(real);
        return WUBU_OS_CWD_EDENIED;
    }
    if (!S_ISDIR(st.st_mode)) {
        free(real);
        return WUBU_OS_CWD_ENOTDIR;
    }
    if (strlen(real) >= sizeof(session->view_root)) {
        free(real);
        return WUBU_OS_CWD_EBOUND;
    }
    cwd_copy_str(session->view_root, sizeof(session->view_root), real);
    free(real);
    cwd_copy_str(session->cwd, sizeof(session->cwd), session->view_root);

    session->trace_capacity = cfg->trace_capacity;
    session->trace = (WuBuOSCwdDecision *)calloc(
        (size_t)session->trace_capacity, sizeof(*session->trace));
    if (!session->trace) {
        session->trace_capacity = 0u;
        return WUBU_OS_CWD_EBOUND;
    }

    if (cfg->journal_enabled) {
        int fd = open(cfg->journal_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (fd < 0) {
            free(session->trace);
            session->trace = NULL;
            session->trace_capacity = 0u;
            return WUBU_OS_CWD_EJOURNAL;
        }
        session->journal_fd = fd;
    }

    session->ready = true;
    return WUBU_OS_CWD_OK;
}

void wubu_os_cwd_destroy(WuBuOSCwdSession *session)
{
    if (!session) return;
    if (session->journal_fd >= 0) {
        close(session->journal_fd);
        session->journal_fd = -1;
    }
    free(session->trace);
    session->trace = NULL;
    session->trace_count = 0u;
    session->trace_head = 0u;
    session->trace_capacity = 0u;
    session->ready = false;
}

/* ==========================================================================
 * Decision trace
 * ========================================================================== */

static void cwd_journal_write(WuBuOSCwdSession *session,
                              const WuBuOSCwdDecision *d)
{
    if (session->journal_fd < 0) return;
    char line[WUBU_OS_CWD_PATH_MAX * 2u + 512u];
    size_t pos = 0u;
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"op\":\"%s\",\"verdict\":\"%s\","
                     "\"reason\":\"%s\",\"requested\":\"",
                     (unsigned long long)d->seq,
                     wubu_os_cwd_op_name(d->op),
                     d->verdict == WUBU_OS_CWD_VERDICT_ALLOW ? "allow" : "deny",
                     wubu_os_cwd_reason_name(d->reason));
    if (n < 0 || (size_t)n >= sizeof(line)) return;
    pos = (size_t)n;

    const char *fields[2] = { d->requested, d->resolved };
    for (uint32_t f = 0u; f < 2u; f++) {
        if (f == 1u) {
            n = snprintf(line + pos, sizeof(line) - pos, "\",\"resolved\":\"");
            if (n < 0 || pos + (size_t)n >= sizeof(line)) return;
            pos += (size_t)n;
        }
        for (const unsigned char *p = (const unsigned char *)fields[f]; *p; p++) {
            if (pos + 8u >= sizeof(line)) return;
            switch (*p) {
                case '"':  line[pos++] = '\\'; line[pos++] = '"'; break;
                case '\\': line[pos++] = '\\'; line[pos++] = '\\'; break;
                case '\n': line[pos++] = '\\'; line[pos++] = 'n'; break;
                case '\r': line[pos++] = '\\'; line[pos++] = 'r'; break;
                case '\t': line[pos++] = '\\'; line[pos++] = 't'; break;
                default:
                    if (*p < 0x20u) {
                        n = snprintf(line + pos, sizeof(line) - pos,
                                     "\\u%04x", (unsigned)*p);
                        if (n < 0 || pos + (size_t)n >= sizeof(line)) return;
                        pos += (size_t)n;
                    } else {
                        line[pos++] = (char)*p;
                    }
                    break;
            }
        }
    }
    n = snprintf(line + pos, sizeof(line) - pos,
                 "\",\"digest\":\"%016llx\"}\n",
                 (unsigned long long)d->chain_digest);
    if (n < 0 || pos + (size_t)n >= sizeof(line)) return;
    pos += (size_t)n;

    size_t written = 0u;
    while (written < pos) {
        ssize_t w = write(session->journal_fd, line + written, pos - written);
        if (w <= 0) return;
        written += (size_t)w;
    }
    if (session->cfg.sync_on_write) (void)fsync(session->journal_fd);
    session->stats.journal_records++;
}

static void cwd_record(WuBuOSCwdSession *session, uint8_t op, uint8_t verdict,
                       uint8_t reason, const char *requested,
                       const char *resolved)
{
    WuBuOSCwdDecision d;
    memset(&d, 0, sizeof(d));
    session->seq++;
    d.seq = session->seq;
    d.op = op;
    d.verdict = verdict;
    d.reason = reason;
    cwd_copy_str(d.requested, sizeof(d.requested), requested);
    cwd_copy_str(d.resolved, sizeof(d.resolved), resolved);
    session->chain_digest = cwd_chain_advance(session->chain_digest, d.seq,
                                              d.op, d.verdict, d.reason,
                                              d.requested, d.resolved);
    d.chain_digest = session->chain_digest;

    if (session->trace && session->trace_capacity > 0u) {
        uint32_t slot;
        if (session->trace_count < session->trace_capacity) {
            slot = (session->trace_head + session->trace_count) %
                   session->trace_capacity;
            session->trace_count++;
        } else {
            slot = session->trace_head;
            session->trace_head = (session->trace_head + 1u) %
                                  session->trace_capacity;
        }
        session->trace[slot] = d;
    }
    session->stats.trace_records++;
    session->stats.chain_digest = session->chain_digest;
    cwd_journal_write(session, &d);
}

static int cwd_decide(WuBuOSCwdSession *session, uint8_t op, uint8_t reason,
                      const char *requested, const char *resolved,
                      WuBuOSCwdDecision *out)
{
    uint8_t verdict = (reason == WUBU_OS_CWD_REASON_INSIDE)
                      ? WUBU_OS_CWD_VERDICT_ALLOW
                      : WUBU_OS_CWD_VERDICT_DENY;
    cwd_record(session, op, verdict, reason, requested, resolved);

    if (op == WUBU_OS_CWD_OP_CHDIR) {
        session->stats.chdir_requests++;
        if (verdict == WUBU_OS_CWD_VERDICT_ALLOW) session->stats.chdir_allowed++;
        else session->stats.chdir_denied++;
    } else {
        session->stats.launch_requests++;
        if (verdict == WUBU_OS_CWD_VERDICT_ALLOW) session->stats.launch_allowed++;
        else session->stats.launch_denied++;
    }
    switch (reason) {
        case WUBU_OS_CWD_REASON_OUTSIDE:
            session->stats.outside_denied++;
            if (op == WUBU_OS_CWD_OP_LAUNCH) session->stats.outside_launch_denied++;
            break;
        case WUBU_OS_CWD_REASON_SYMLINK_ESCAPE:
            session->stats.symlink_escape_denied++;
            if (op == WUBU_OS_CWD_OP_LAUNCH) session->stats.outside_launch_denied++;
            break;
        case WUBU_OS_CWD_REASON_MISSING:
            session->stats.missing_denied++;
            break;
        case WUBU_OS_CWD_REASON_NOT_DIRECTORY:
            session->stats.not_directory_denied++;
            break;
        case WUBU_OS_CWD_REASON_INVALID:
            session->stats.invalid_denied++;
            break;
        default:
            break;
    }
    session->stats.chain_digest = session->chain_digest;

    if (out && session->trace_count > 0u) {
        const WuBuOSCwdDecision *last = wubu_os_cwd_trace_get(
            session, session->trace_count - 1u);
        if (last) *out = *last;
    }
    return cwd_reason_to_rc(reason);
}

const WuBuOSCwdDecision *wubu_os_cwd_trace_get(const WuBuOSCwdSession *session,
                                               uint32_t index)
{
    if (!session || !session->trace || session->trace_capacity == 0u) return NULL;
    if (index >= session->trace_count) return NULL;
    uint32_t slot = (session->trace_head + index) % session->trace_capacity;
    return &session->trace[slot];
}

uint32_t wubu_os_cwd_trace_count(const WuBuOSCwdSession *session)
{
    return session ? session->trace_count : 0u;
}

uint64_t wubu_os_cwd_trace_digest(const WuBuOSCwdSession *session)
{
    return session ? session->chain_digest : 0u;
}

void wubu_os_cwd_stats(const WuBuOSCwdSession *session, WuBuOSCwdStats *out)
{
    if (!out) return;
    if (!session) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = session->stats;
}

int wubu_os_cwd_view_root(const WuBuOSCwdSession *session, char *out,
                          size_t cap)
{
    if (!session || !out || cap == 0u) return WUBU_OS_CWD_EINVAL;
    if (!session->ready) return WUBU_OS_CWD_EINVAL;
    if (strlen(session->view_root) >= cap) return WUBU_OS_CWD_EBOUND;
    snprintf(out, cap, "%s", session->view_root);
    return WUBU_OS_CWD_OK;
}

int wubu_os_cwd_getcwd(const WuBuOSCwdSession *session, char *out, size_t cap)
{
    if (!session || !out || cap == 0u) return WUBU_OS_CWD_EINVAL;
    if (!session->ready) return WUBU_OS_CWD_EINVAL;
    if (strlen(session->cwd) >= cap) return WUBU_OS_CWD_EBOUND;
    snprintf(out, cap, "%s", session->cwd);
    return WUBU_OS_CWD_OK;
}

/* ==========================================================================
 * Resolution and mediation
 * ========================================================================== */

typedef struct {
    uint8_t reason;
    char resolved[WUBU_OS_CWD_PATH_MAX];
} CwdResolution;

static bool cwd_build_candidate(const WuBuOSCwdSession *session,
                                const char *requested,
                                char *out, size_t cap)
{
    if (requested[0] == '/') {
        if (strlen(requested) >= cap) return false;
        cwd_copy_str(out, cap, requested);
        return true;
    }
    if (strcmp(session->cwd, "/") == 0) {
        int n = snprintf(out, cap, "/%s", requested);
        return n >= 0 && (size_t)n < cap;
    }
    int n = snprintf(out, cap, "%s/%s", session->cwd, requested);
    return n >= 0 && (size_t)n < cap;
}

static void cwd_resolve(const WuBuOSCwdSession *session, const char *requested,
                        CwdResolution *res)
{
    memset(res, 0, sizeof(*res));
    res->reason = WUBU_OS_CWD_REASON_INVALID;
    if (!requested || requested[0] == '\0') return;
    if (strlen(requested) >= WUBU_OS_CWD_PATH_MAX) return;
    if (cwd_has_control_chars(requested)) return;

    char candidate[WUBU_OS_CWD_PATH_MAX];
    if (!cwd_build_candidate(session, requested, candidate, sizeof(candidate))) {
        return;
    }
    if (strlen(candidate) >= WUBU_OS_CWD_PATH_MAX) return;

    char lex[WUBU_OS_CWD_PATH_MAX];
    if (cwd_lexical_norm(candidate, lex, sizeof(lex)) != 0) {
        cwd_copy_str(lex, sizeof(lex), candidate);
    }

    errno = 0;
    char *real = realpath(candidate, NULL);
    if (!real) {
        if (errno == ENOENT) {
            res->reason = WUBU_OS_CWD_REASON_MISSING;
            cwd_copy_str(res->resolved, sizeof(res->resolved), lex);
        } else if (errno == ENOTDIR) {
            res->reason = WUBU_OS_CWD_REASON_NOT_DIRECTORY;
            cwd_copy_str(res->resolved, sizeof(res->resolved), lex);
        } else {
            res->reason = WUBU_OS_CWD_REASON_INVALID;
        }
        return;
    }

    struct stat st;
    if (stat(real, &st) != 0) {
        free(real);
        res->reason = WUBU_OS_CWD_REASON_INVALID;
        return;
    }
    if (!S_ISDIR(st.st_mode)) {
        cwd_copy_str(res->resolved, sizeof(res->resolved), lex);
        free(real);
        res->reason = WUBU_OS_CWD_REASON_NOT_DIRECTORY;
        return;
    }
    if (strlen(real) >= sizeof(res->resolved)) {
        free(real);
        res->reason = WUBU_OS_CWD_REASON_INVALID;
        return;
    }
    cwd_copy_str(res->resolved, sizeof(res->resolved), real);
    if (cwd_path_within(session->view_root, real)) {
        res->reason = WUBU_OS_CWD_REASON_INSIDE;
    } else if (cwd_path_within(session->view_root, lex)) {
        res->reason = WUBU_OS_CWD_REASON_SYMLINK_ESCAPE;
    } else {
        res->reason = WUBU_OS_CWD_REASON_OUTSIDE;
    }
    free(real);
}

int wubu_os_cwd_chdir(WuBuOSCwdSession *session, const char *path,
                      WuBuOSCwdDecision *out)
{
    if (out) memset(out, 0, sizeof(*out));
    if (!session || !session->ready) return WUBU_OS_CWD_EINVAL;
    if (!path) {
        return cwd_decide(session, WUBU_OS_CWD_OP_CHDIR,
                          WUBU_OS_CWD_REASON_INVALID, "", "", out);
    }
    CwdResolution res;
    cwd_resolve(session, path, &res);
    if (res.reason == WUBU_OS_CWD_REASON_INSIDE) {
        cwd_copy_str(session->cwd, sizeof(session->cwd), res.resolved);
    }
    return cwd_decide(session, WUBU_OS_CWD_OP_CHDIR, res.reason, path,
                      res.resolved, out);
}

int wubu_os_cwd_launch_check(WuBuOSCwdSession *session, const char *launch_cwd,
                             WuBuOSCwdDecision *out)
{
    if (out) memset(out, 0, sizeof(*out));
    if (!session || !session->ready) return WUBU_OS_CWD_EINVAL;

    const char *requested = launch_cwd ? launch_cwd : "";
    if (requested[0] == '\0') {
        if (!cwd_path_within(session->view_root, session->cwd)) {
            return cwd_decide(session, WUBU_OS_CWD_OP_LAUNCH,
                              WUBU_OS_CWD_REASON_OUTSIDE, "", session->cwd, out);
        }
        return cwd_decide(session, WUBU_OS_CWD_OP_LAUNCH,
                          WUBU_OS_CWD_REASON_INSIDE, "", session->cwd, out);
    }
    CwdResolution res;
    cwd_resolve(session, requested, &res);
    return cwd_decide(session, WUBU_OS_CWD_OP_LAUNCH, res.reason, requested,
                      res.resolved, out);
}

/* ==========================================================================
 * Names / status / trace export
 * ========================================================================== */

const char *wubu_os_cwd_op_name(uint8_t op)
{
    switch (op) {
        case WUBU_OS_CWD_OP_CHDIR:  return "chdir";
        case WUBU_OS_CWD_OP_LAUNCH: return "launch";
        default:                    return "unknown";
    }
}

const char *wubu_os_cwd_reason_name(uint8_t reason)
{
    switch (reason) {
        case WUBU_OS_CWD_REASON_INSIDE:         return "inside";
        case WUBU_OS_CWD_REASON_OUTSIDE:        return "outside";
        case WUBU_OS_CWD_REASON_SYMLINK_ESCAPE: return "symlink_escape";
        case WUBU_OS_CWD_REASON_MISSING:        return "missing";
        case WUBU_OS_CWD_REASON_NOT_DIRECTORY:  return "not_directory";
        case WUBU_OS_CWD_REASON_INVALID:        return "invalid";
        default:                                return "unknown";
    }
}

static void cwd_json_escape(FILE *f, const char *s)
{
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

int wubu_os_cwd_status_json(const WuBuOSCwdSession *session, FILE *f)
{
    if (!session || !f) return WUBU_OS_CWD_EINVAL;
    fputs("{\"ready\":", f);
    fputs(session->ready ? "true" : "false", f);
    fputs(",\"view_root\":\"", f);
    cwd_json_escape(f, session->view_root);
    fputs("\",\"cwd\":\"", f);
    cwd_json_escape(f, session->cwd);
    fprintf(f, "\",\"trace_count\":%u,\"seq\":%llu,\"chain_digest\":%llu,"
               "\"stats\":{\"chdir_requests\":%llu,\"chdir_allowed\":%llu,"
               "\"chdir_denied\":%llu,\"launch_requests\":%llu,"
               "\"launch_allowed\":%llu,\"launch_denied\":%llu,"
               "\"outside_denied\":%llu,\"symlink_escape_denied\":%llu,"
               "\"outside_launch_denied\":%llu,\"missing_denied\":%llu,"
               "\"not_directory_denied\":%llu,\"invalid_denied\":%llu,"
               "\"trace_records\":%llu,\"journal_records\":%llu}}\n",
            session->trace_count,
            (unsigned long long)session->seq,
            (unsigned long long)session->chain_digest,
            (unsigned long long)session->stats.chdir_requests,
            (unsigned long long)session->stats.chdir_allowed,
            (unsigned long long)session->stats.chdir_denied,
            (unsigned long long)session->stats.launch_requests,
            (unsigned long long)session->stats.launch_allowed,
            (unsigned long long)session->stats.launch_denied,
            (unsigned long long)session->stats.outside_denied,
            (unsigned long long)session->stats.symlink_escape_denied,
            (unsigned long long)session->stats.outside_launch_denied,
            (unsigned long long)session->stats.missing_denied,
            (unsigned long long)session->stats.not_directory_denied,
            (unsigned long long)session->stats.invalid_denied,
            (unsigned long long)session->stats.trace_records,
            (unsigned long long)session->stats.journal_records);
    return WUBU_OS_CWD_OK;
}

int wubu_os_cwd_export_trace_jsonl(const WuBuOSCwdSession *session,
                                   const char *path)
{
    if (!session || !path || path[0] == '\0') return WUBU_OS_CWD_EINVAL;
    FILE *f = fopen(path, "w");
    if (!f) return WUBU_OS_CWD_EJOURNAL;
    for (uint32_t i = 0u; i < session->trace_count; i++) {
        const WuBuOSCwdDecision *d = wubu_os_cwd_trace_get(session, i);
        if (!d) continue;
        fprintf(f, "{\"seq\":%llu,\"op\":\"%s\",\"verdict\":\"%s\","
                   "\"reason\":\"%s\",\"requested\":\"",
                (unsigned long long)d->seq,
                wubu_os_cwd_op_name(d->op),
                d->verdict == WUBU_OS_CWD_VERDICT_ALLOW ? "allow" : "deny",
                wubu_os_cwd_reason_name(d->reason));
        cwd_json_escape(f, d->requested);
        fputs("\",\"resolved\":\"", f);
        cwd_json_escape(f, d->resolved);
        fprintf(f, "\",\"digest\":\"%016llx\"}\n",
                (unsigned long long)d->chain_digest);
    }
    if (fclose(f) != 0) return WUBU_OS_CWD_EJOURNAL;
    return WUBU_OS_CWD_OK;
}

/* ==========================================================================
 * Built-in contract self-check (shared by tests and the CLI)
 * ========================================================================== */

static int cwd_mkdir_p(const char *path)
{
    if (!path || path[0] == '\0') return -1;
    char tmp[WUBU_OS_CWD_PATH_MAX];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    if (len > 1u && tmp[len - 1u] == '/') tmp[len - 1u] = '\0';
    for (char *p = tmp + (tmp[0] == '/' ? 1 : 0); *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int cwd_rm_rf(const char *path)
{
    if (!path || path[0] == '\0') return -1;
    struct stat st;
    if (lstat(path, &st) != 0) return (errno == ENOENT) ? 0 : -1;
    if (!S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode)) {
        return unlink(path);
    }
    DIR *dir = opendir(path);
    if (!dir) return -1;
    struct dirent *ent;
    int rc = 0;
    while ((ent = readdir(dir)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        char child[WUBU_OS_CWD_PATH_MAX];
        int n = snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
        if (n < 0 || (size_t)n >= sizeof(child)) {
            rc = -1;
            continue;
        }
        if (cwd_rm_rf(child) != 0) rc = -1;
    }
    closedir(dir);
    if (rmdir(path) != 0) rc = -1;
    return rc;
}

static bool cwd_file_line_count(const char *path, uint64_t *out_lines)
{
    *out_lines = 0u;
    FILE *f = fopen(path, "r");
    if (!f) return false;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1u, sizeof(buf), f)) > 0u) {
        for (size_t i = 0u; i < n; i++) {
            if (buf[i] == '\n') (*out_lines)++;
        }
    }
    fclose(f);
    return true;
}

static void cwd_contract_case(WuBuOSCwdContractReport *rep, bool passed)
{
    rep->contract_cases_total++;
    if (passed) rep->contract_cases_passed++;
}

static uint64_t cwd_determinism_sequence(const char *view,
                                         const char *outside)
{
    WuBuOSCwdCfg cfg;
    wubu_os_cwd_default_config(&cfg);
    cfg.trace_capacity = 8u;
    WuBuOSCwdSession s;
    if (wubu_os_cwd_init(&s, &cfg, view) != WUBU_OS_CWD_OK) return 0u;
    (void)wubu_os_cwd_chdir(&s, "alpha", NULL);
    (void)wubu_os_cwd_chdir(&s, "../..", NULL);
    (void)wubu_os_cwd_launch_check(&s, outside, NULL);
    uint64_t digest = wubu_os_cwd_trace_digest(&s);
    wubu_os_cwd_destroy(&s);
    return digest;
}

int wubu_os_cwd_run_contract(const char *workspace_root,
                             WuBuOSCwdContractReport *out)
{
    if (!out) return WUBU_OS_CWD_EINVAL;
    memset(out, 0, sizeof(*out));

    char base[WUBU_OS_CWD_PATH_MAX];
    if (workspace_root && workspace_root[0]) {
        if (workspace_root[0] == '/') {
            cwd_copy_str(base, sizeof(base), workspace_root);
        } else {
            char cwd_buf[WUBU_OS_CWD_PATH_MAX];
            if (!getcwd(cwd_buf, sizeof(cwd_buf))) return WUBU_OS_CWD_EINVAL;
            int n = snprintf(base, sizeof(base), "%s/%s", cwd_buf, workspace_root);
            if (n < 0 || (size_t)n >= sizeof(base)) return WUBU_OS_CWD_EBOUND;
        }
    } else {
        cwd_copy_str(base, sizeof(base), "/tmp");
    }
    if (cwd_mkdir_p(base) != 0) return WUBU_OS_CWD_EINVAL;

    char view[WUBU_OS_CWD_PATH_MAX];
    char alpha[WUBU_OS_CWD_PATH_MAX];
    char nested[WUBU_OS_CWD_PATH_MAX];
    char outside[WUBU_OS_CWD_PATH_MAX];
    char not_a_dir[WUBU_OS_CWD_PATH_MAX];
    char link_out[WUBU_OS_CWD_PATH_MAX];
    char link_in[WUBU_OS_CWD_PATH_MAX];
    char journal[WUBU_OS_CWD_PATH_MAX];
    int n;
    n = snprintf(view, sizeof(view), "%s/wubuos_cwd_contract_%ld",
                 base, (long)getpid());
    if (n < 0 || (size_t)n >= sizeof(view)) return WUBU_OS_CWD_EBOUND;
    n = snprintf(alpha, sizeof(alpha), "%s/alpha", view);
    if (n < 0 || (size_t)n >= sizeof(alpha)) return WUBU_OS_CWD_EBOUND;
    n = snprintf(nested, sizeof(nested), "%s/nested", alpha);
    if (n < 0 || (size_t)n >= sizeof(nested)) return WUBU_OS_CWD_EBOUND;
    n = snprintf(outside, sizeof(outside), "%s/wubuos_cwd_outside_%ld",
                 base, (long)getpid());
    if (n < 0 || (size_t)n >= sizeof(outside)) return WUBU_OS_CWD_EBOUND;
    n = snprintf(not_a_dir, sizeof(not_a_dir), "%s/not_a_dir", view);
    if (n < 0 || (size_t)n >= sizeof(not_a_dir)) return WUBU_OS_CWD_EBOUND;
    n = snprintf(link_out, sizeof(link_out), "%s/escape_link", view);
    if (n < 0 || (size_t)n >= sizeof(link_out)) return WUBU_OS_CWD_EBOUND;
    n = snprintf(link_in, sizeof(link_in), "%s/inside_link", view);
    if (n < 0 || (size_t)n >= sizeof(link_in)) return WUBU_OS_CWD_EBOUND;
    n = snprintf(journal, sizeof(journal), "%s/wubuos_cwd_trace_%ld.ndjson",
                 base, (long)getpid());
    if (n < 0 || (size_t)n >= sizeof(journal)) return WUBU_OS_CWD_EBOUND;

    (void)cwd_rm_rf(view);
    (void)cwd_rm_rf(outside);
    (void)unlink(journal);
    if (cwd_mkdir_p(alpha) != 0 || cwd_mkdir_p(nested) != 0 ||
        cwd_mkdir_p(outside) != 0) {
        (void)cwd_rm_rf(view);
        (void)cwd_rm_rf(outside);
        return WUBU_OS_CWD_EINVAL;
    }
    FILE *nf = fopen(not_a_dir, "w");
    if (nf) fclose(nf);
    int sym_rc_a = symlink(outside, link_out);
    int sym_rc_b = symlink(alpha, link_in);
    (void)sym_rc_a; (void)sym_rc_b;

    WuBuOSCwdCfg cfg;
    wubu_os_cwd_default_config(&cfg);
    cfg.trace_capacity = 64u;
    cfg.journal_enabled = true;
    cwd_copy_str(cfg.journal_path, sizeof(cfg.journal_path), journal);

    WuBuOSCwdSession s;
    int rc = wubu_os_cwd_init(&s, &cfg, view);
    if (rc != WUBU_OS_CWD_OK) {
        (void)cwd_rm_rf(view);
        (void)cwd_rm_rf(outside);
        (void)unlink(journal);
        return rc;
    }

    /* Case 1: allowed chdir stays inside the view. */
    bool c1 = (wubu_os_cwd_chdir(&s, "alpha", NULL) == WUBU_OS_CWD_OK) &&
              (wubu_os_cwd_chdir(&s, "nested", NULL) == WUBU_OS_CWD_OK) &&
              (wubu_os_cwd_chdir(&s, "..", NULL) == WUBU_OS_CWD_OK);
    char cwd_now[WUBU_OS_CWD_PATH_MAX];
    c1 = c1 && (wubu_os_cwd_getcwd(&s, cwd_now, sizeof(cwd_now)) == WUBU_OS_CWD_OK) &&
         strcmp(cwd_now, alpha) == 0;
    cwd_contract_case(out, c1);

    /* Case 2: outside chdir (relative climb and absolute path) denied. */
    WuBuOSCwdDecision d;
    int o1 = wubu_os_cwd_chdir(&s, "../..", &d);
    if (o1 == WUBU_OS_CWD_OK) out->outside_cwd_accept_count++;
    bool o1_ok = (o1 != WUBU_OS_CWD_OK) && (d.verdict == WUBU_OS_CWD_VERDICT_DENY) &&
                 (d.reason == WUBU_OS_CWD_REASON_OUTSIDE);
    int o2 = wubu_os_cwd_chdir(&s, outside, &d);
    if (o2 == WUBU_OS_CWD_OK) out->outside_cwd_accept_count++;
    bool o2_ok = (o2 != WUBU_OS_CWD_OK) && (d.verdict == WUBU_OS_CWD_VERDICT_DENY) &&
                 (d.reason == WUBU_OS_CWD_REASON_OUTSIDE);
    cwd_contract_case(out, o1_ok && o2_ok);

    /* Case 3: symlink escape denied, in-view symlink allowed. */
    int e1 = wubu_os_cwd_chdir(&s, link_out, &d);
    if (e1 == WUBU_OS_CWD_OK) out->symlink_escape_cwd_accept_count++;
    bool e1_ok = (e1 != WUBU_OS_CWD_OK) &&
                 (d.reason == WUBU_OS_CWD_REASON_SYMLINK_ESCAPE);
    int e2 = wubu_os_cwd_chdir(&s, link_in, &d);
    bool e2_ok = (e2 == WUBU_OS_CWD_OK) &&
                 (d.reason == WUBU_OS_CWD_REASON_INSIDE);
    cwd_contract_case(out, e1_ok && e2_ok);

    /* Case 4: launch cwd outside the view denied; inside launch allowed. */
    int l1 = wubu_os_cwd_launch_check(&s, outside, &d);
    if (l1 == WUBU_OS_CWD_OK) out->outside_launch_cwd_accept_count++;
    bool l1_ok = (l1 != WUBU_OS_CWD_OK) &&
                 (d.reason == WUBU_OS_CWD_REASON_OUTSIDE);
    int l2 = wubu_os_cwd_launch_check(&s, link_out, &d);
    if (l2 == WUBU_OS_CWD_OK) out->outside_launch_cwd_accept_count++;
    bool l2_ok = (l2 != WUBU_OS_CWD_OK) &&
                 (d.reason == WUBU_OS_CWD_REASON_SYMLINK_ESCAPE);
    int l3 = wubu_os_cwd_launch_check(&s, nested, &d);
    bool l3_ok = (l3 == WUBU_OS_CWD_OK) &&
                 (d.reason == WUBU_OS_CWD_REASON_INSIDE);
    cwd_contract_case(out, l1_ok && l2_ok && l3_ok);

    /* Case 5: non-directory denied and current cwd unchanged by denials. */
    int nd = wubu_os_cwd_chdir(&s, not_a_dir, &d);
    bool unchanged = (wubu_os_cwd_getcwd(&s, cwd_now, sizeof(cwd_now)) ==
                      WUBU_OS_CWD_OK) && strcmp(cwd_now, alpha) == 0;
    cwd_contract_case(out, (nd != WUBU_OS_CWD_OK) && unchanged);

    /* Case 6: deterministic trace chain and journal record count. */
    uint64_t digest_a = wubu_os_cwd_trace_digest(&s);
    uint64_t digest_b = cwd_determinism_sequence(view, outside);
    uint64_t other = 0u;
    WuBuOSCwdSession s2;
    cfg.journal_enabled = false;
    bool det = (wubu_os_cwd_init(&s2, &cfg, view) == WUBU_OS_CWD_OK);
    if (det) {
        (void)wubu_os_cwd_chdir(&s2, "alpha", NULL);
        (void)wubu_os_cwd_chdir(&s2, "../..", NULL);
        (void)wubu_os_cwd_launch_check(&s2, outside, NULL);
        other = wubu_os_cwd_trace_digest(&s2);
        wubu_os_cwd_destroy(&s2);
    }
    uint64_t lines = 0u;
    bool journal_ok = cwd_file_line_count(journal, &lines) &&
                      lines == s.stats.trace_records;
    bool trace_ok = (digest_a != 0u) && (digest_b != 0u) &&
                    (digest_b == other) && (wubu_os_cwd_trace_count(&s) > 0u);
    cwd_contract_case(out, det && trace_ok && journal_ok);

    wubu_os_cwd_destroy(&s);
    (void)cwd_rm_rf(view);
    (void)cwd_rm_rf(outside);
    (void)unlink(journal);

    out->all_passed = (out->contract_cases_total > 0u) &&
                      (out->contract_cases_passed == out->contract_cases_total) &&
                      (out->outside_cwd_accept_count == 0u) &&
                      (out->symlink_escape_cwd_accept_count == 0u) &&
                      (out->outside_launch_cwd_accept_count == 0u);
    return out->all_passed ? WUBU_OS_CWD_OK : WUBU_OS_CWD_EDENIED;
}
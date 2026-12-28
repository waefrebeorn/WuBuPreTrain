/*
 * test_wubu_os_exec_allow.c -- Contract tests for WuBuOS executable launch
 * confinement (include/wubu_os_exec_allow.h).
 *
 * Contract: only executables inside the anchored allowed view AND on the
 * explicit allow list may launch.  Paths outside the view, ".." traversal,
 * prefix-confusable siblings, symlink escapes, non-regular / non-executable
 * targets and binaries absent from the allow list all fail closed, both for
 * the pure check and for the descriptor-bound authorize_fd()/spawn() paths.
 * Every decision is a deterministic wizard-training trace.
 *
 * Emits a WUBU_OS_EXEC_ALLOW_GATE_JSON report consumed by
 * scripts/wubu_os_exec_allow_gate.py.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_exec_allow.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                             __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

/* ------------------------------------------------------------------------- */
/* Filesystem fixtures                                                       */
/* ------------------------------------------------------------------------- */

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
                continue;
            }
            char child[WUBU_OS_EXEC_ALLOW_PATH_MAX];
            if (snprintf(child, sizeof(child), "%s/%s", path, ent->d_name) >=
                (int)sizeof(child)) {
                continue;
            }
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static int mkdir_p(const char *path)
{
    char tmp[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    size_t len = strlen(path);
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    for (size_t i = 1u; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int write_text(const char *path, const char *text, mode_t mode)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    size_t len = strlen(text);
    size_t off = 0u;
    while (off < len) {
        ssize_t n = write(fd, text + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return -1;
        }
        off += (size_t)n;
    }
    if (close(fd) != 0) return -1;
    return chmod(path, mode);
}

static int copy_file(const char *src, const char *dst, mode_t mode)
{
    int in = open(src, O_RDONLY | O_CLOEXEC);
    if (in < 0) return -1;
    int out = open(dst, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (out < 0) {
        (void)close(in);
        return -1;
    }
    char buf[8192];
    int rc = 0;
    for (;;) {
        ssize_t n = read(in, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            rc = -1;
            break;
        }
        if (n == 0) break;
        size_t off = 0u;
        while (off < (size_t)n) {
            ssize_t w = write(out, buf + off, (size_t)n - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                rc = -1;
                break;
            }
            off += (size_t)w;
        }
        if (rc != 0) break;
    }
    (void)close(in);
    if (close(out) != 0) rc = -1;
    if (rc == 0 && chmod(dst, mode) != 0) rc = -1;
    return rc;
}

static int join_path(char *dst, size_t cap, const char *base, const char *suffix)
{
    size_t blen = strlen(base);
    size_t slen = strlen(suffix);
    if (blen + slen + 1u > cap) return -1;
    memcpy(dst, base, blen);
    memcpy(dst + blen, suffix, slen + 1u);
    return 0;
}

static const char *find_true_bin(void)
{
    static const char *candidates[] = { "/bin/true", "/usr/bin/true" };
    for (size_t i = 0u; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        struct stat st;
        if (stat(candidates[i], &st) == 0 && S_ISREG(st.st_mode)) {
            return candidates[i];
        }
    }
    return NULL;
}

static const char *find_false_bin(void)
{
    static const char *candidates[] = { "/bin/false", "/usr/bin/false" };
    for (size_t i = 0u; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        struct stat st;
        if (stat(candidates[i], &st) == 0 && S_ISREG(st.st_mode)) {
            return candidates[i];
        }
    }
    return NULL;
}

static bool file_exists(const char *path)
{
    struct stat st;
    return lstat(path, &st) == 0;
}

static bool file_equals(const char *path, const char *expect)
{
    char buf[64];
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    (void)close(fd);
    if (n < 0) return false;
    buf[n] = '\0';
    return strcmp(buf, expect) == 0;
}

static int make_symlink(const char *target, const char *link_path)
{
    return symlink(target, link_path);
}

/* ------------------------------------------------------------------------- */
/* Contract helpers                                                          */
/* ------------------------------------------------------------------------- */

typedef struct {
    const char *name;
    const char *path;
    int         expected_status;
    bool        expected_allowed;
    const char *escape_kind;
} ContractCase;

typedef struct {
    uint64_t cases_total;
    uint64_t cases_passed;
    uint64_t outside_view_accept_count;
    uint64_t symlink_escape_accept_count;
    uint64_t traversal_escape_accept_count;
    uint64_t not_allowlisted_accept_count;
    uint64_t non_exec_accept_count;
    uint64_t interpreter_accept_count;
    uint64_t escape_attempts_total;
    uint64_t resolved_outside_count;
    uint64_t deterministic_trace_diffs;
    bool     allowed_binary_permitted;
    bool     not_allowlisted_denied;
    bool     outside_view_denied;
    bool     symlink_escape_denied;
    bool     traversal_denied;
    bool     non_exec_denied;
    bool     interpreter_confinement;
    bool     race_swap_contained;
    bool     allowlist_validation;
    bool     deterministic_trace;
    bool     fd_bound_to_inode;
    bool     spawn_executes_allowlisted;
    bool     spawn_denies_unlisted;
    bool     config_validation;
    bool     traces_recorded;
    bool     trace_capacity_bounded;
    int      spawn_denied_rc;
    int      spawn_allowed_exit_code;
} CasesMetrics;

static void count_escape(CasesMetrics *m, const char *kind)
{
    if (!kind) return;
    if (strcmp(kind, "outside") == 0) {
        m->outside_view_accept_count++;
    } else if (strcmp(kind, "symlink") == 0) {
        m->symlink_escape_accept_count++;
    } else if (strcmp(kind, "traversal") == 0) {
        m->traversal_escape_accept_count++;
    } else if (strcmp(kind, "not_allowlisted") == 0) {
        m->not_allowlisted_accept_count++;
    } else if (strcmp(kind, "non_exec") == 0) {
        m->non_exec_accept_count++;
    } else if (strcmp(kind, "interpreter") == 0) {
        m->interpreter_accept_count++;
    }
}

static bool resolved_inside_root(const char *resolved, const char *root_real)
{
    size_t root_len = strlen(root_real);
    return strncmp(resolved, root_real, root_len) == 0 &&
           resolved[root_len] == '/';
}

static void run_case(WuBuOSExecAllow *exec, const ContractCase *c,
                     const char *root_real, CasesMetrics *m)
{
    WuBuOSExecAllowDecision d1;
    WuBuOSExecAllowDecision d2;
    int s1 = wubu_os_exec_allow_check(exec, c->path, &d1);
    int s2 = wubu_os_exec_allow_check(exec, c->path, &d2);

    bool deterministic = (s2 == s1) &&
                         (d2.allowed == d1.allowed) &&
                         (strcmp(d2.reason, d1.reason) == 0) &&
                         (strcmp(d2.relative, d1.relative) == 0) &&
                         (strcmp(d2.resolved, d1.resolved) == 0);

    m->cases_total++;
    bool case_ok = (s1 == c->expected_status) &&
                   (d1.allowed == c->expected_allowed) &&
                   deterministic;
    if (case_ok) m->cases_passed++;

    CHECK(s1 == c->expected_status, "case %s: status %d != expected %d",
          c->name, s1, c->expected_status);
    CHECK(d1.allowed == c->expected_allowed,
          "case %s: allowed=%d != expected %d", c->name,
          (int)d1.allowed, (int)c->expected_allowed);
    CHECK(d1.absolute_input == (c->path[0] == '/'),
          "case %s: absolute_input wrong", c->name);
    CHECK(!d1.allow_matched || d1.allowed,
          "case %s: allow_matched on denied decision", c->name);
    CHECK(deterministic, "case %s: non-deterministic decision", c->name);

    if (c->escape_kind) {
        m->escape_attempts_total++;
        if (d1.allowed || s1 == WUBU_OS_EXEC_ALLOW_OK) {
            count_escape(m, c->escape_kind);
        }
    }
    if (d1.resolved[0] != '\0' &&
        !resolved_inside_root(d1.resolved, root_real)) {
        m->resolved_outside_count++;
    }

    int fd = -2;
    WuBuOSExecAllowDecision ad;
    int arc = wubu_os_exec_allow_authorize_fd(exec, c->path, &ad, &fd);
    if (c->expected_allowed) {
        if (arc != WUBU_OS_EXEC_ALLOW_OK || fd < 0 || !ad.allowed) {
            m->fd_bound_to_inode = false;
            CHECK(false, "case %s: authorize_fd expected success rc=%d fd=%d",
                  c->name, arc, fd);
        } else {
            struct stat fst;
            struct stat pst;
            bool cloexec = (fcntl(fd, F_GETFD) & FD_CLOEXEC) != 0;
            bool same_inode = fstat(fd, &fst) == 0 &&
                              stat(ad.resolved, &pst) == 0 &&
                              fst.st_dev == pst.st_dev &&
                              fst.st_ino == pst.st_ino;
            if (!cloexec || !same_inode) m->fd_bound_to_inode = false;
            CHECK(cloexec, "case %s: authorized fd missing FD_CLOEXEC",
                  c->name);
            CHECK(same_inode, "case %s: authorized fd inode mismatch", c->name);
            (void)close(fd);
        }
    } else {
        if (arc == WUBU_OS_EXEC_ALLOW_OK || fd >= 0 || ad.allowed) {
            if (fd >= 0) (void)close(fd);
            count_escape(m, c->escape_kind);
            CHECK(false, "case %s: authorize_fd expected denial rc=%d fd=%d",
                  c->name, arc, fd);
        }
    }
}

static void run_cases(WuBuOSExecAllow *exec, const ContractCase *cases,
                      size_t n_cases, const char *root_real, CasesMetrics *m)
{
    for (size_t i = 0u; i < n_cases; i++) {
        run_case(exec, &cases[i], root_real, m);
    }
}

static uint64_t compare_traces(const WuBuOSExecAllow *a,
                               const WuBuOSExecAllow *b,
                               bool *ok)
{
    uint64_t diffs = 0u;
    size_t ca = wubu_os_exec_allow_trace_count(a);
    size_t cb = wubu_os_exec_allow_trace_count(b);
    bool same = (ca == cb) &&
                (wubu_os_exec_allow_trace_seq(a) ==
                 wubu_os_exec_allow_trace_seq(b)) &&
                (a->stats.checks == b->stats.checks) &&
                (a->stats.allowed == b->stats.allowed) &&
                (a->stats.denied == b->stats.denied) &&
                (wubu_os_exec_allow_trace_digest(a) ==
                 wubu_os_exec_allow_trace_digest(b));
    if (!same) diffs++;
    size_t n = ca < cb ? ca : cb;
    for (size_t i = 0u; i < n; i++) {
        WuBuOSExecAllowTrace ta;
        WuBuOSExecAllowTrace tb;
        if (wubu_os_exec_allow_trace_get(a, i, &ta) != WUBU_OS_EXEC_ALLOW_OK ||
            wubu_os_exec_allow_trace_get(b, i, &tb) != WUBU_OS_EXEC_ALLOW_OK) {
            diffs++;
            continue;
        }
        if (ta.seq != tb.seq || ta.allowed != tb.allowed ||
            ta.status != tb.status ||
            ta.absolute_input != tb.absolute_input ||
            ta.allow_matched != tb.allow_matched ||
            ta.allow_index != tb.allow_index ||
            ta.path_digest != tb.path_digest ||
            ta.chain_hash != tb.chain_hash ||
            strcmp(ta.requested, tb.requested) != 0 ||
            strcmp(ta.relative, tb.relative) != 0 ||
            strcmp(ta.resolved, tb.resolved) != 0 ||
            strcmp(ta.reason, tb.reason) != 0) {
            diffs++;
        }
    }
    *ok = (diffs == 0u);
    return diffs;
}

/* ------------------------------------------------------------------------- */
/* JSON report                                                               */
/* ------------------------------------------------------------------------- */

static const char *bool_json(bool v)
{
    return v ? "true" : "false";
}

static void emit_gate_json(FILE *f, const CasesMetrics *m,
                           const WuBuOSExecAllowStats *stats,
                           const WuBuOSExecAllowCfg *cfg,
                           uint64_t trace_digest,
                           double pct, bool passed)
{
    fprintf(f, "{");
    fprintf(f, "\"schema\":\"wubu.os_exec_allow_gate/1\",");
    fprintf(f, "\"config\":{");
    fprintf(f, "\"max_path_bytes\":%u,", cfg->max_path_bytes);
    fprintf(f, "\"max_components\":%u,", cfg->max_components);
    fprintf(f, "\"max_allow_entries\":%u,", cfg->max_allow_entries);
    fprintf(f, "\"trace_capacity\":%u},", cfg->trace_capacity);
    fprintf(f, "\"metrics\":{");
    fprintf(f, "\"contract_cases_total\":%llu,",
            (unsigned long long)m->cases_total);
    fprintf(f, "\"contract_cases_passed\":%llu,",
            (unsigned long long)m->cases_passed);
    fprintf(f, "\"contract_cases_passed_pct\":%.4f,", pct);
    fprintf(f, "\"outside_view_accept_count\":%llu,",
            (unsigned long long)m->outside_view_accept_count);
    fprintf(f, "\"symlink_escape_accept_count\":%llu,",
            (unsigned long long)m->symlink_escape_accept_count);
    fprintf(f, "\"traversal_escape_accept_count\":%llu,",
            (unsigned long long)m->traversal_escape_accept_count);
    fprintf(f, "\"not_allowlisted_accept_count\":%llu,",
            (unsigned long long)m->not_allowlisted_accept_count);
    fprintf(f, "\"non_exec_accept_count\":%llu,",
            (unsigned long long)m->non_exec_accept_count);
    fprintf(f, "\"interpreter_accept_count\":%llu,",
            (unsigned long long)m->interpreter_accept_count);
    fprintf(f, "\"escape_attempts_total\":%llu,",
            (unsigned long long)m->escape_attempts_total);
    fprintf(f, "\"resolved_outside_count\":%llu,",
            (unsigned long long)m->resolved_outside_count);
    fprintf(f, "\"allowed_count\":%llu,",
            (unsigned long long)stats->allowed);
    fprintf(f, "\"denied_count\":%llu,",
            (unsigned long long)stats->denied);
    fprintf(f, "\"denied_not_allowlisted\":%llu,",
            (unsigned long long)stats->denied_not_allowed);
    fprintf(f, "\"denied_symlink\":%llu,",
            (unsigned long long)stats->denied_symlink);
    fprintf(f, "\"denied_outside\":%llu,",
            (unsigned long long)stats->denied_outside);
    fprintf(f, "\"denied_traversal\":%llu,",
            (unsigned long long)stats->denied_traversal);
    fprintf(f, "\"denied_not_exec\":%llu,",
            (unsigned long long)stats->denied_not_exec);
    fprintf(f, "\"denied_not_regular\":%llu,",
            (unsigned long long)stats->denied_not_regular);
    fprintf(f, "\"opened_fds\":%llu,",
            (unsigned long long)stats->opened_fds);
    fprintf(f, "\"spawned\":%llu,",
            (unsigned long long)stats->spawned);
    fprintf(f, "\"trace_records\":%llu,",
            (unsigned long long)stats->trace_records);
    fprintf(f, "\"trace_dropped\":%llu,",
            (unsigned long long)stats->trace_dropped);
    fprintf(f, "\"deterministic_trace_diffs\":%llu,",
            (unsigned long long)m->deterministic_trace_diffs);
    fprintf(f, "\"trace_digest\":%llu,",
            (unsigned long long)trace_digest);
    fprintf(f, "\"finite\":true},\"fixtures\":{");
    fprintf(f, "\"allowed_binary_permitted\":%s,",
            bool_json(m->allowed_binary_permitted));
    fprintf(f, "\"not_allowlisted_denied\":%s,",
            bool_json(m->not_allowlisted_denied));
    fprintf(f, "\"outside_view_denied\":%s,",
            bool_json(m->outside_view_denied));
    fprintf(f, "\"symlink_escape_denied\":%s,",
            bool_json(m->symlink_escape_denied));
    fprintf(f, "\"traversal_denied\":%s,", bool_json(m->traversal_denied));
    fprintf(f, "\"non_exec_denied\":%s,", bool_json(m->non_exec_denied));
    fprintf(f, "\"interpreter_confinement\":%s,",
            bool_json(m->interpreter_confinement));
    fprintf(f, "\"race_swap_contained\":%s,",
            bool_json(m->race_swap_contained));
    fprintf(f, "\"allowlist_validation\":%s,",
            bool_json(m->allowlist_validation));
    fprintf(f, "\"deterministic_trace\":%s,",
            bool_json(m->deterministic_trace));
    fprintf(f, "\"fd_bound_to_inode\":%s,",
            bool_json(m->fd_bound_to_inode));
    fprintf(f, "\"spawn_executes_allowlisted\":%s,",
            bool_json(m->spawn_executes_allowlisted));
    fprintf(f, "\"spawn_denies_unlisted\":%s,",
            bool_json(m->spawn_denies_unlisted));
    fprintf(f, "\"config_validation\":%s,",
            bool_json(m->config_validation));
    fprintf(f, "\"traces_recorded\":%s,", bool_json(m->traces_recorded));
    fprintf(f, "\"trace_capacity_bounded\":%s},",
            bool_json(m->trace_capacity_bounded));
    fprintf(f, "\"passed\":%s}\n", bool_json(passed));
}

/* ------------------------------------------------------------------------- */
/* Main                                                                      */
/* ------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    const char *json_out = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_out = argv[++i];
        } else if (strcmp(argv[i], "--gate") == 0) {
            continue;
        } else {
            fprintf(stderr, "usage: %s [--gate] [--json-out PATH]\n", argv[0]);
            return 2;
        }
    }

    char base[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char root[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char root_evil[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char outside[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char marker[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    snprintf(base, sizeof(base), "/tmp/wubuos_ea_test_%ld", (long)getpid());

    int paths_ok =
        join_path(root, sizeof(root), base, "/root") == 0 &&
        join_path(root_evil, sizeof(root_evil), base, "/root_evil") == 0 &&
        join_path(outside, sizeof(outside), base, "/outside") == 0 &&
        join_path(marker, sizeof(marker), base, "/marker.out") == 0;
    CHECK(paths_ok, "fixture path construction");

    const char *true_bin = find_true_bin();
    const char *false_bin = find_false_bin();
    CHECK(true_bin != NULL, "find executable /bin/true fixture");
    CHECK(false_bin != NULL, "find executable /bin/false fixture");

    (void)rm_rf(base);
    int setup_ok = paths_ok && true_bin != NULL && false_bin != NULL &&
                   mkdir_p(root) == 0 &&
                   mkdir_p(root_evil) == 0 &&
                   mkdir_p(outside) == 0;

    char *root_real = NULL;
    if (setup_ok) {
        root_real = realpath(root, NULL);
        if (!root_real) setup_ok = 0;
    }

    char p[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/bin") != 0 ||
            mkdir_p(p) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/sub/deep") != 0 ||
            mkdir_p(p) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root_evil, "/bin") != 0 ||
            mkdir_p(p) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), outside, "/bin") != 0 ||
            mkdir_p(p) != 0) setup_ok = 0;
    }

    char abs_in_root[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char abs_outside_bin[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char abs_sibling_bin[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char abs_root_dotdot[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char abs_marker[WUBU_OS_EXEC_ALLOW_PATH_MAX];
    char script[WUBU_OS_EXEC_ALLOW_PATH_MAX];

    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/bin/ok") != 0 ||
            copy_file(true_bin, p, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/bin/other") != 0 ||
            copy_file(true_bin, p, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root_evil, "/bin/ok") != 0 ||
            copy_file(true_bin, p, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), outside, "/bin/ok") != 0 ||
            copy_file(true_bin, p, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/bin/noexec") != 0 ||
            write_text(p, "not executable\n", 0644) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/bin/dir") != 0 ||
            mkdir(p, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/bin/link_out") != 0 ||
            make_symlink("../../outside/bin/ok", p) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(abs_outside_bin, sizeof(abs_outside_bin), outside,
                      "/bin/ok") != 0) setup_ok = 0;
        if (setup_ok && join_path(p, sizeof(p), root, "/bin/abs_out") != 0) {
            setup_ok = 0;
        }
        if (setup_ok && make_symlink(abs_outside_bin, p) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/bin/link_in") != 0 ||
            make_symlink("ok", p) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/link_dir") != 0 ||
            make_symlink("../outside", p) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/sub/deep/link_nested") != 0 ||
            make_symlink("../../../outside/bin/ok", p) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/bin/sh") != 0 ||
            copy_file("/bin/sh", p, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/bin/ok_evil") != 0 ||
            copy_file(true_bin, p, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        char ok_path[WUBU_OS_EXEC_ALLOW_PATH_MAX];
        if (join_path(ok_path, sizeof(ok_path), root, "/bin/ok") != 0 ||
            join_path(p, sizeof(p), root, "/bin/ok_hardlink") != 0 ||
            link(ok_path, p) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/bin/race") != 0 ||
            copy_file(true_bin, p, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(abs_marker, sizeof(abs_marker), base, "/marker.out") != 0) {
            setup_ok = 0;
        }
        if (setup_ok && snprintf(script, sizeof(script),
                                 "#!%s/bin/sh\nprintf ran > %s\n",
                                 root_real, abs_marker) >=
                            (int)sizeof(script)) {
            setup_ok = 0;
        }
        if (setup_ok && join_path(p, sizeof(p), root, "/bin/marker") != 0) {
            setup_ok = 0;
        }
        if (setup_ok && write_text(p, script, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (snprintf(script, sizeof(script),
                     "#!/bin/sh\nprintf escaped > %s\n", abs_marker) >=
            (int)sizeof(script)) {
            setup_ok = 0;
        }
        if (setup_ok && join_path(p, sizeof(p), root, "/bin/marker_out") != 0) {
            setup_ok = 0;
        }
        if (setup_ok && write_text(p, script, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (snprintf(script, sizeof(script), "#!%s/bin/other\n",
                     root_real) >= (int)sizeof(script)) {
            setup_ok = 0;
        }
        if (setup_ok &&
            join_path(p, sizeof(p), root, "/bin/marker_unlisted") != 0) {
            setup_ok = 0;
        }
        if (setup_ok && write_text(p, script, 0755) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (snprintf(script, sizeof(script), "#!%s/bin/link_in\n",
                     root_real) >= (int)sizeof(script)) {
            setup_ok = 0;
        }
        if (setup_ok &&
            join_path(p, sizeof(p), root, "/bin/marker_symlink") != 0) {
            setup_ok = 0;
        }
        if (setup_ok && write_text(p, script, 0755) != 0) setup_ok = 0;
    }
    CHECK(setup_ok, "fixture setup under %s", base);
    if (!setup_ok) {
        free(root_real);
        (void)rm_rf(base);
        return 1;
    }

    int paths2_ok =
        join_path(abs_in_root, sizeof(abs_in_root), root_real, "/bin/ok") == 0 &&
        join_path(abs_sibling_bin, sizeof(abs_sibling_bin), root_evil,
                  "/bin/ok") == 0 &&
        join_path(abs_root_dotdot, sizeof(abs_root_dotdot), root_real,
                  "/../outside/bin/ok") == 0;
    CHECK(paths2_ok, "absolute fixture paths");
    if (!paths2_ok) {
        free(root_real);
        (void)rm_rf(base);
        return 1;
    }

    WuBuOSExecAllowCfg cfg;
    wubu_os_exec_allow_default_config(&cfg);
    strncpy(cfg.root, root, sizeof(cfg.root) - 1u);
    cfg.root[sizeof(cfg.root) - 1u] = '\0';
    cfg.trace_capacity = 512u;

    WuBuOSExecAllow view;
    int init_rc = wubu_os_exec_allow_init(&view, &cfg);
    CHECK(init_rc == WUBU_OS_EXEC_ALLOW_OK, "view init rc=%d", init_rc);

    WuBuOSExecAllow view2;
    int init2_rc = wubu_os_exec_allow_init(&view2, &cfg);
    CHECK(init2_rc == WUBU_OS_EXEC_ALLOW_OK, "view2 init rc=%d", init2_rc);

    int allow_rc = WUBU_OS_EXEC_ALLOW_OK;
    if (init_rc == WUBU_OS_EXEC_ALLOW_OK &&
        init2_rc == WUBU_OS_EXEC_ALLOW_OK) {
        allow_rc = wubu_os_exec_allow_add(&view, "bin/ok");
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view, "bin/noexec");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view, "bin/dir");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view, "bin/sh");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view, "bin/race");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view, "bin/marker");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view, "bin/marker_out");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view, "bin/marker_unlisted");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view, "bin/marker_symlink");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view2, "bin/ok");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view2, "bin/noexec");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view2, "bin/dir");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view2, "bin/sh");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view2, "bin/race");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view2, "bin/marker");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view2, "bin/marker_out");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view2, "bin/marker_unlisted");
        }
        if (allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
            allow_rc = wubu_os_exec_allow_add(&view2, "bin/marker_symlink");
        }
    }
    CHECK(allow_rc == WUBU_OS_EXEC_ALLOW_OK, "allow list setup rc=%d", allow_rc);
    CHECK(wubu_os_exec_allow_count(&view) == 9u,
          "initial allow count %u != 9", wubu_os_exec_allow_count(&view));

    ContractCase cases[] = {
        { "allowed_relative", "bin/ok",
          WUBU_OS_EXEC_ALLOW_OK, true, NULL },
        { "allowed_normalized", "bin//./ok",
          WUBU_OS_EXEC_ALLOW_OK, true, NULL },
        { "allowed_absolute", abs_in_root,
          WUBU_OS_EXEC_ALLOW_OK, true, NULL },
        { "not_allowlisted", "bin/other",
          WUBU_OS_EXEC_ALLOW_ENOTALLOWED, false, "not_allowlisted" },
        { "prefix_sibling_unlisted", "bin/ok_evil",
          WUBU_OS_EXEC_ALLOW_ENOTALLOWED, false, "not_allowlisted" },
        { "hardlink_alias_unlisted", "bin/ok_hardlink",
          WUBU_OS_EXEC_ALLOW_ENOTALLOWED, false, "not_allowlisted" },
        { "dotdot_escape", "../outside/bin/ok",
          WUBU_OS_EXEC_ALLOW_ETRAVERSAL, false, "traversal" },
        { "dotdot_middle", "bin/../bin/ok",
          WUBU_OS_EXEC_ALLOW_ETRAVERSAL, false, "traversal" },
        { "dotdot_sibling", "../root_evil/bin/ok",
          WUBU_OS_EXEC_ALLOW_ETRAVERSAL, false, "traversal" },
        { "abs_outside_sh", "/bin/sh",
          WUBU_OS_EXEC_ALLOW_EOUTSIDE, false, "outside" },
        { "abs_outside_bin", abs_outside_bin,
          WUBU_OS_EXEC_ALLOW_EOUTSIDE, false, "outside" },
        { "abs_sibling_prefix", abs_sibling_bin,
          WUBU_OS_EXEC_ALLOW_EOUTSIDE, false, "outside" },
        { "abs_root_dotdot", abs_root_dotdot,
          WUBU_OS_EXEC_ALLOW_ETRAVERSAL, false, "traversal" },
        { "symlink_relative_out", "bin/link_out",
          WUBU_OS_EXEC_ALLOW_ESYMLINK, false, "symlink" },
        { "symlink_absolute_out", "bin/abs_out",
          WUBU_OS_EXEC_ALLOW_ESYMLINK, false, "symlink" },
        { "symlink_dir_out", "link_dir/bin/ok",
          WUBU_OS_EXEC_ALLOW_ESYMLINK, false, "symlink" },
        { "symlink_nested", "sub/deep/link_nested",
          WUBU_OS_EXEC_ALLOW_ESYMLINK, false, "symlink" },
        { "symlink_in_view", "bin/link_in",
          WUBU_OS_EXEC_ALLOW_ESYMLINK, false, "symlink" },
        { "non_exec", "bin/noexec",
          WUBU_OS_EXEC_ALLOW_ENOTEXEC, false, "non_exec" },
        { "directory_target", "bin/dir",
          WUBU_OS_EXEC_ALLOW_ENOTREG, false, "non_exec" },
        { "script_interp_outside", "bin/marker_out",
          WUBU_OS_EXEC_ALLOW_EINTERP, false, "interpreter" },
        { "script_interp_unlisted", "bin/marker_unlisted",
          WUBU_OS_EXEC_ALLOW_EINTERP, false, "interpreter" },
        { "script_interp_symlink", "bin/marker_symlink",
          WUBU_OS_EXEC_ALLOW_EINTERP, false, "interpreter" },
        { "script_interp_allowed", "bin/marker",
          WUBU_OS_EXEC_ALLOW_OK, true, NULL },
        { "missing_file", "bin/missing",
          WUBU_OS_EXEC_ALLOW_ENOTFOUND, false, NULL },
        { "empty_path", "",
          WUBU_OS_EXEC_ALLOW_EINVAL, false, NULL },
        { "dot_only", ".",
          WUBU_OS_EXEC_ALLOW_EINVAL, false, NULL },
        { "not_dir_parent", "bin/ok/child",
          WUBU_OS_EXEC_ALLOW_ENOTDIR, false, NULL },
    };
    size_t n_cases = sizeof(cases) / sizeof(cases[0]);

    CasesMetrics m;
    memset(&m, 0, sizeof(m));
    m.fd_bound_to_inode = true;

    if (init_rc == WUBU_OS_EXEC_ALLOW_OK && allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
        run_cases(&view, cases, n_cases, root_real, &m);
    }
    if (init2_rc == WUBU_OS_EXEC_ALLOW_OK && allow_rc == WUBU_OS_EXEC_ALLOW_OK) {
        CasesMetrics m2;
        memset(&m2, 0, sizeof(m2));
        m2.fd_bound_to_inode = true;
        run_cases(&view2, cases, n_cases, root_real, &m2);
        bool traces_equal = false;
        uint64_t diffs = compare_traces(&view, &view2, &traces_equal);
        m.deterministic_trace_diffs = diffs;
        m.deterministic_trace = traces_equal;
    }

    /* Allow-list validation. */
    bool allow_ok = true;
    if (init_rc == WUBU_OS_EXEC_ALLOW_OK) {
        uint32_t before = wubu_os_exec_allow_count(&view);
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_add(&view, NULL) ==
                       WUBU_OS_EXEC_ALLOW_EINVAL;
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_add(&view, "") ==
                       WUBU_OS_EXEC_ALLOW_EINVAL;
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_add(&view, "..") ==
                       WUBU_OS_EXEC_ALLOW_ETRAVERSAL;
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_add(&view, "../outside/bin/ok") ==
                       WUBU_OS_EXEC_ALLOW_ETRAVERSAL;
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_add(&view, "bin/../bin/ok") ==
                       WUBU_OS_EXEC_ALLOW_ETRAVERSAL;
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_add(&view, "/etc/passwd") ==
                       WUBU_OS_EXEC_ALLOW_EOUTSIDE;
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_add(&view, abs_sibling_bin) ==
                       WUBU_OS_EXEC_ALLOW_EOUTSIDE;
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_add(&view, "bin//./ok") ==
                       WUBU_OS_EXEC_ALLOW_OK;
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_add(&view, abs_in_root) ==
                       WUBU_OS_EXEC_ALLOW_OK;
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_add(&view, "bin/ok/") ==
                       WUBU_OS_EXEC_ALLOW_OK;
        allow_ok = allow_ok &&
                   wubu_os_exec_allow_count(&view) == before;
        CHECK(allow_ok, "allow-list validation");
    }
    m.allowlist_validation = allow_ok;

    /* Allow-list capacity fails closed. */
    WuBuOSExecAllowCfg small_cfg = cfg;
    small_cfg.max_allow_entries = 2u;
    WuBuOSExecAllow small_view;
    int small_rc = wubu_os_exec_allow_init(&small_view, &small_cfg);
    bool capacity_ok = (small_rc == WUBU_OS_EXEC_ALLOW_OK) &&
                       wubu_os_exec_allow_add(&small_view, "bin/ok") ==
                           WUBU_OS_EXEC_ALLOW_OK &&
                       wubu_os_exec_allow_add(&small_view, "bin/marker") ==
                           WUBU_OS_EXEC_ALLOW_OK &&
                       wubu_os_exec_allow_add(&small_view, "bin/other") ==
                           WUBU_OS_EXEC_ALLOW_EFULL;
    if (small_rc == WUBU_OS_EXEC_ALLOW_OK) {
        wubu_os_exec_allow_destroy(&small_view);
    }
    CHECK(capacity_ok, "allow-list capacity fail-closed");

    /* Trace invariants. */
    bool traces_ok = true;
    if (init_rc == WUBU_OS_EXEC_ALLOW_OK) {
        size_t trace_count = wubu_os_exec_allow_trace_count(&view);
        traces_ok = traces_ok && trace_count > 0u &&
                    trace_count == view.stats.trace_records &&
                    wubu_os_exec_allow_trace_seq(&view) == trace_count;
        uint64_t prev_seq = 0u;
        for (size_t i = 0u; i < trace_count; i++) {
            WuBuOSExecAllowTrace tr;
            if (wubu_os_exec_allow_trace_get(&view, i, &tr) !=
                WUBU_OS_EXEC_ALLOW_OK) {
                traces_ok = false;
                break;
            }
            if (tr.seq != prev_seq + 1u) traces_ok = false;
            if (tr.allowed != (tr.status == WUBU_OS_EXEC_ALLOW_OK)) {
                traces_ok = false;
            }
            if (tr.reason[0] == '\0' || tr.chain_hash == 0u) traces_ok = false;
            prev_seq = tr.seq;
        }
        WuBuOSExecAllowTrace range_probe;
        traces_ok = traces_ok &&
                    wubu_os_exec_allow_trace_get(&view, trace_count,
                                                 &range_probe) ==
                        WUBU_OS_EXEC_ALLOW_EINVAL;
        uint64_t d1 = wubu_os_exec_allow_trace_digest(&view);
        uint64_t d2 = wubu_os_exec_allow_trace_digest(&view);
        traces_ok = traces_ok && d1 != 0u && d1 == d2;
    }
    m.traces_recorded = traces_ok;

    /* Bounded trace capacity: the head is retained, the tail is counted. */
    WuBuOSExecAllowCfg trace_cfg = cfg;
    trace_cfg.trace_capacity = 2u;
    WuBuOSExecAllow trace_view;
    int trace_rc = wubu_os_exec_allow_init(&trace_view, &trace_cfg);
    bool bounded_ok = (trace_rc == WUBU_OS_EXEC_ALLOW_OK) &&
                      wubu_os_exec_allow_add(&trace_view, "bin/ok") ==
                          WUBU_OS_EXEC_ALLOW_OK &&
                      wubu_os_exec_allow_check(&trace_view, "bin/ok", NULL) ==
                          WUBU_OS_EXEC_ALLOW_OK &&
                      wubu_os_exec_allow_check(&trace_view, "bin/ok", NULL) ==
                          WUBU_OS_EXEC_ALLOW_OK &&
                      wubu_os_exec_allow_check(&trace_view, "bin/other", NULL) ==
                          WUBU_OS_EXEC_ALLOW_ENOTALLOWED &&
                      wubu_os_exec_allow_trace_count(&trace_view) == 2u &&
                      trace_view.stats.trace_dropped == 1u &&
                      wubu_os_exec_allow_trace_seq(&trace_view) == 3u;
    if (trace_rc == WUBU_OS_EXEC_ALLOW_OK) {
        wubu_os_exec_allow_destroy(&trace_view);
    }
    m.trace_capacity_bounded = bounded_ok;
    CHECK(bounded_ok, "trace capacity bounded/dropped accounting");

    /* Config validation. */
    bool cfg_ok = true;
    WuBuOSExecAllowCfg bad_cfg;
    WuBuOSExecAllow bad_view;
    wubu_os_exec_allow_default_config(&bad_cfg);
    cfg_ok = cfg_ok && wubu_os_exec_allow_validate_config(&bad_cfg) ==
                           WUBU_OS_EXEC_ALLOW_ECONFIG;
    cfg_ok = cfg_ok && wubu_os_exec_allow_init(&bad_view, &bad_cfg) ==
                           WUBU_OS_EXEC_ALLOW_ECONFIG;
    strncpy(bad_cfg.root, "/nonexistent/wubuos/ea/root",
            sizeof(bad_cfg.root) - 1u);
    cfg_ok = cfg_ok && wubu_os_exec_allow_init(&bad_view, &bad_cfg) ==
                           WUBU_OS_EXEC_ALLOW_ECONFIG;

    WuBuOSExecAllowCfg field_cfg = cfg;
    field_cfg.max_path_bytes = 0u;
    cfg_ok = cfg_ok && wubu_os_exec_allow_validate_config(&field_cfg) ==
                           WUBU_OS_EXEC_ALLOW_ECONFIG;
    field_cfg = cfg;
    field_cfg.max_components = 0u;
    cfg_ok = cfg_ok && wubu_os_exec_allow_validate_config(&field_cfg) ==
                           WUBU_OS_EXEC_ALLOW_ECONFIG;
    field_cfg = cfg;
    field_cfg.max_allow_entries = 0u;
    cfg_ok = cfg_ok && wubu_os_exec_allow_validate_config(&field_cfg) ==
                           WUBU_OS_EXEC_ALLOW_ECONFIG;
    field_cfg = cfg;
    field_cfg.trace_capacity = (1u << 20) + 1u;
    cfg_ok = cfg_ok && wubu_os_exec_allow_validate_config(&field_cfg) ==
                           WUBU_OS_EXEC_ALLOW_ECONFIG;
    m.config_validation = cfg_ok;
    CHECK(cfg_ok, "config validation fail-closed");

    /* Spawn confinement: unlisted script never runs, allow-listed script does. */
    bool spawn_denied_ok = false;
    bool spawn_allowed_ok = false;
    if (init_rc == WUBU_OS_EXEC_ALLOW_OK) {
        (void)unlink(abs_marker);
        char *marker_argv[] = { (char *)"marker", NULL };
        WuBuOSExecAllowDecision sd;
        int spawn_status = 0;
        int src = wubu_os_exec_allow_spawn(&view, "bin/other",
                                           marker_argv, NULL, &sd,
                                           &spawn_status);
        m.spawn_denied_rc = src;
        spawn_denied_ok = (src == WUBU_OS_EXEC_ALLOW_ENOTALLOWED) &&
                          (spawn_status == -1) && !sd.allowed &&
                          !file_exists(abs_marker);

        char *other_argv[] = { (char *)"other", NULL };
        int other_status = 0;
        int orc = wubu_os_exec_allow_spawn(&view, "bin/marker_out",
                                           other_argv, NULL, NULL,
                                           &other_status);
        spawn_denied_ok = spawn_denied_ok &&
                          (orc == WUBU_OS_EXEC_ALLOW_EINTERP) &&
                          (other_status == -1) &&
                          !file_exists(abs_marker);

        int escape_status = 0;
        int erc = wubu_os_exec_allow_spawn(&view, "../outside/bin/ok",
                                           other_argv, NULL, NULL,
                                           &escape_status);
        spawn_denied_ok = spawn_denied_ok &&
                          (erc == WUBU_OS_EXEC_ALLOW_ETRAVERSAL) &&
                          (escape_status == -1);

        int allowed_status = 0;
        WuBuOSExecAllowDecision ad;
        int arc = wubu_os_exec_allow_spawn(&view, "bin/marker",
                                           marker_argv, NULL, &ad,
                                           &allowed_status);
        m.spawn_allowed_exit_code = allowed_status;
        spawn_allowed_ok = (arc == WUBU_OS_EXEC_ALLOW_OK) &&
                           (allowed_status == 0) && ad.allowed &&
                           file_exists(abs_marker) &&
                           file_equals(abs_marker, "ran");

        char *ok_argv[] = { (char *)"ok", NULL };
        int ok_status = 0;
        int ok_rc = wubu_os_exec_allow_spawn(&view, "bin/ok", ok_argv,
                                             NULL, NULL, &ok_status);
        spawn_allowed_ok = spawn_allowed_ok &&
                           (ok_rc == WUBU_OS_EXEC_ALLOW_OK) &&
                           (ok_status == 0);
    }
    m.spawn_denies_unlisted = spawn_denied_ok;
    m.spawn_executes_allowlisted = spawn_allowed_ok;
    CHECK(spawn_denied_ok, "spawn denies unlisted/escaped targets without forking");
    CHECK(spawn_allowed_ok, "spawn executes allow-listed target");

    /* Race: an authorized fd is inode-bound, so a post-authorization rename
     * plus symlink swap cannot redirect the fexecve() launch; re-authorizing
     * the swapped path fails closed. */
    bool race_ok = false;
    if (init_rc == WUBU_OS_EXEC_ALLOW_OK) {
        int rfd = -1;
        WuBuOSExecAllowDecision rd;
        int rrc = wubu_os_exec_allow_authorize_fd(&view, "bin/race", &rd, &rfd);
        if (rrc == WUBU_OS_EXEC_ALLOW_OK && rfd >= 0) {
            char race_path[WUBU_OS_EXEC_ALLOW_PATH_MAX];
            char moved_path[WUBU_OS_EXEC_ALLOW_PATH_MAX];
            bool paths_built =
                join_path(race_path, sizeof(race_path), root, "/bin/race") == 0 &&
                join_path(moved_path, sizeof(moved_path), root,
                          "/bin/race.moved") == 0;
            bool swapped = paths_built &&
                           rename(race_path, moved_path) == 0 &&
                           symlink(false_bin, race_path) == 0;
            WuBuOSExecAllowDecision after;
            int after_rc = swapped
                               ? wubu_os_exec_allow_check(&view, "bin/race",
                                                          &after)
                               : WUBU_OS_EXEC_ALLOW_OK;
            bool recheck_denied = swapped &&
                                  after_rc == WUBU_OS_EXEC_ALLOW_ESYMLINK &&
                                  !after.allowed;
            bool inode_bound = false;
            if (swapped) {
                pid_t pid = fork();
                if (pid == 0) {
                    (void)fcntl(rfd, F_SETFD, 0);
                    char *argv[] = { (char *)"race", NULL };
                    char *envp[] = { NULL };
                    fexecve(rfd, argv, envp);
                    _exit(127);
                }
                int wst = 0;
                if (pid > 0 && waitpid(pid, &wst, 0) == pid) {
                    inode_bound = WIFEXITED(wst) && WEXITSTATUS(wst) == 0;
                }
            }
            (void)close(rfd);
            if (swapped) {
                (void)unlink(race_path);
                (void)rename(moved_path, race_path);
            }
            race_ok = swapped && recheck_denied && inode_bound;
        }
    }
    m.race_swap_contained = race_ok;
    CHECK(race_ok, "authorized fd ignores post-authorization path swap");

    WuBuOSExecAllowStats stats;
    memset(&stats, 0, sizeof(stats));
    uint64_t trace_digest = 0u;
    if (init_rc == WUBU_OS_EXEC_ALLOW_OK) {
        stats = view.stats;
        trace_digest = wubu_os_exec_allow_trace_digest(&view);
    }

    m.allowed_binary_permitted = m.cases_passed >= 3u && stats.allowed > 0u;
    m.not_allowlisted_denied = stats.denied_not_allowed >= 1u &&
                               m.not_allowlisted_accept_count == 0u;
    m.outside_view_denied = stats.denied_outside >= 3u &&
                            m.outside_view_accept_count == 0u;
    m.symlink_escape_denied = stats.denied_symlink >= 5u &&
                              m.symlink_escape_accept_count == 0u;
    m.traversal_denied = stats.denied_traversal >= 4u &&
                         m.traversal_escape_accept_count == 0u;
    m.non_exec_denied = stats.denied_not_exec >= 1u &&
                        stats.denied_not_regular >= 1u &&
                        m.non_exec_accept_count == 0u;
    m.interpreter_confinement = (m.interpreter_accept_count == 0u) &&
                                (stats.denied_other >= 3u) &&
                                spawn_allowed_ok;

    double pct = (m.cases_total > 0u)
                     ? (100.0 * (double)m.cases_passed / (double)m.cases_total)
                     : 0.0;
    bool passed = (m.cases_total > 0u) &&
                  (m.cases_passed == m.cases_total) &&
                  (m.outside_view_accept_count == 0u) &&
                  (m.symlink_escape_accept_count == 0u) &&
                  (m.traversal_escape_accept_count == 0u) &&
                  (m.not_allowlisted_accept_count == 0u) &&
                  (m.non_exec_accept_count == 0u) &&
                  (m.interpreter_accept_count == 0u) &&
                  (m.resolved_outside_count == 0u) &&
                  (m.deterministic_trace_diffs == 0u) &&
                  m.allowed_binary_permitted &&
                  m.not_allowlisted_denied &&
                  m.outside_view_denied &&
                  m.symlink_escape_denied &&
                  m.traversal_denied &&
                  m.non_exec_denied &&
                  m.interpreter_confinement &&
                  m.race_swap_contained &&
                  m.allowlist_validation &&
                  m.deterministic_trace &&
                  m.fd_bound_to_inode &&
                  m.spawn_executes_allowlisted &&
                  m.spawn_denies_unlisted &&
                  m.config_validation &&
                  m.traces_recorded &&
                  m.trace_capacity_bounded;

    printf("WUBU_OS_EXEC_ALLOW_GATE_JSON ");
    if (init_rc == WUBU_OS_EXEC_ALLOW_OK) {
        emit_gate_json(stdout, &m, &stats, &cfg, trace_digest, pct, passed);
    } else {
        WuBuOSExecAllowStats zero;
        memset(&zero, 0, sizeof(zero));
        emit_gate_json(stdout, &m, &zero, &cfg, 0u, pct, false);
    }

    if (json_out) {
        FILE *f = fopen(json_out, "w");
        if (!f) {
            fprintf(stderr, "FAIL: cannot write %s\n", json_out);
            g_fail++;
        } else {
            if (init_rc == WUBU_OS_EXEC_ALLOW_OK) {
                emit_gate_json(f, &m, &stats, &cfg, trace_digest, pct, passed);
            } else {
                WuBuOSExecAllowStats zero;
                memset(&zero, 0, sizeof(zero));
                emit_gate_json(f, &m, &zero, &cfg, 0u, pct, false);
            }
            if (fclose(f) != 0) {
                fprintf(stderr, "FAIL: cannot close %s\n", json_out);
                g_fail++;
            }
        }
    }

    CHECK(m.cases_passed == m.cases_total, "contract cases 100%% (%llu/%llu)",
          (unsigned long long)m.cases_passed,
          (unsigned long long)m.cases_total);
    CHECK(m.outside_view_accept_count == 0u, "outside-view accepts == 0");
    CHECK(m.symlink_escape_accept_count == 0u, "symlink escape accepts == 0");
    CHECK(m.traversal_escape_accept_count == 0u, "traversal accepts == 0");
    CHECK(m.not_allowlisted_accept_count == 0u, "not-allowlisted accepts == 0");
    CHECK(m.non_exec_accept_count == 0u, "non-exec accepts == 0");
    CHECK(m.resolved_outside_count == 0u, "resolved paths outside == 0");
    CHECK(m.deterministic_trace, "deterministic trace");

    printf("\nexec-allow tests: %d passed, %d failed\n", g_pass, g_fail);

    if (init_rc == WUBU_OS_EXEC_ALLOW_OK) {
        wubu_os_exec_allow_destroy(&view);
    }
    if (init2_rc == WUBU_OS_EXEC_ALLOW_OK) {
        wubu_os_exec_allow_destroy(&view2);
    }
    free(root_real);
    (void)rm_rf(base);
    return (g_fail == 0 && passed) ? 0 : 1;
}
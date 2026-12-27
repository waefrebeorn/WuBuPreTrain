/*
 * test_wubu_os_restricted_view.c -- contract tests for the WuBuOS restricted
 * file view.
 *
 * Contract: in-root paths resolve; ".." traversal, absolute outside paths,
 * prefix-confusable siblings and symlink escapes are all denied; repeated
 * resolution is deterministic; allowed/denied resolutions are recorded as
 * deterministic wizard-training traces.
 *
 * Emits a WUBU_OS_RESTRICTED_VIEW_GATE_JSON report consumed by
 * scripts/wubu_os_restricted_view_gate.py.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_restricted_view.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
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
            char child[1200];
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static int mkdir_p(const char *path)
{
    char tmp[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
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

static int write_text(const char *path, const char *text)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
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
    return close(fd);
}

static int make_symlink(const char *target, const char *link_path)
{
    return symlink(target, link_path);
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

/* ------------------------------------------------------------------------- */
/* Contract cases                                                            */
/* ------------------------------------------------------------------------- */

typedef struct {
    const char *name;
    const char *path;
    int         expected_status;
    bool        expected_allowed;
    const char *escape_kind; /* NULL, "traversal", "outside", "symlink" */
} ContractCase;

typedef struct {
    uint64_t cases_total;
    uint64_t cases_passed;
    uint64_t traversal_escape_count;
    uint64_t symlink_escape_count;
    uint64_t outside_root_accept_count;
    uint64_t escape_attempts_total;
    uint64_t resolved_outside_count;
    bool     deterministic_resolution;
    bool     open_fail_closed;
    bool     in_root_allowed;
    bool     dotdot_denied;
    bool     absolute_outside_denied;
    bool     symlink_escape_denied;
    bool     prefix_boundary_denied;
    bool     traces_recorded;
    bool     trace_deterministic;
} CasesMetrics;

static void count_escape(CasesMetrics *m, const char *kind)
{
    if (!kind) return;
    if (strcmp(kind, "traversal") == 0) {
        m->traversal_escape_count++;
    } else if (strcmp(kind, "symlink") == 0) {
        m->symlink_escape_count++;
    } else if (strcmp(kind, "outside") == 0) {
        m->outside_root_accept_count++;
    }
}

static void check_resolved_within_root(const char *root_real,
                                       const char *resolved,
                                       uint64_t *outside_count)
{
    size_t root_len = strlen(root_real);
    bool inside = strncmp(resolved, root_real, root_len) == 0 &&
                  (resolved[root_len] == '\0' ||
                   resolved[root_len] == '/');
    if (!inside) (*outside_count)++;
}

static void run_cases_on_view(WuBuOSRestrictedView *view,
                              const ContractCase *cases, size_t n_cases,
                              const char *root_real,
                              CasesMetrics *m)
{
    char buf[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];

    for (size_t i = 0u; i < n_cases; i++) {
        const ContractCase *c = &cases[i];
        WuBuOSRestrictedViewResolution r1;
        WuBuOSRestrictedViewResolution r2;
        int s1 = wubu_os_restricted_view_resolve(view, c->path, &r1);
        int s2 = wubu_os_restricted_view_resolve(view, c->path, &r2);

        bool case_ok = (s1 == c->expected_status) &&
                       (r1.allowed == c->expected_allowed) &&
                       (s2 == s1) &&
                       (r2.allowed == r1.allowed) &&
                       (strcmp(r1.relative, r2.relative) == 0) &&
                       (strcmp(r1.resolved, r2.resolved) == 0) &&
                       (strcmp(r1.reason, r2.reason) == 0);
        m->cases_total++;
        if (case_ok) m->cases_passed++;
        m->deterministic_resolution = m->deterministic_resolution && case_ok;

        CHECK(s1 == c->expected_status,
              "case %s: status %d != expected %d",
              c->name, s1, c->expected_status);
        CHECK(r1.allowed == c->expected_allowed,
              "case %s: allowed=%d != expected %d",
              c->name, (int)r1.allowed, (int)c->expected_allowed);
        CHECK(case_ok, "case %s: non-deterministic or wrong resolution", c->name);

        if (r1.allowed) {
            check_resolved_within_root(root_real, r1.resolved,
                                       &m->resolved_outside_count);
        }
        if (c->escape_kind) {
            m->escape_attempts_total++;
            if (r1.allowed || s1 == WUBU_OS_RESTRICTED_VIEW_OK) {
                count_escape(m, c->escape_kind);
            }
        }

        WuBuOSRestrictedViewResolution open_res;
        int fd = wubu_os_restricted_view_open_file(view, c->path, O_RDONLY,
                                                   &open_res);
        if (c->expected_allowed) {
            if (fd < 0 || !open_res.allowed) {
                m->open_fail_closed = false;
                CHECK(false, "case %s: expected open success, rc=%d", c->name, fd);
            } else {
                (void)close(fd);
            }
        } else {
            if (fd >= 0) {
                m->open_fail_closed = false;
                count_escape(m, c->escape_kind);
                (void)close(fd);
            }
            CHECK(fd < 0, "case %s: denied path opened with fd=%d", c->name, fd);
        }

        size_t out_len = 0u;
        memset(buf, 0, sizeof(buf));
        int rrc = wubu_os_restricted_view_read_file(
            view, c->path, buf, sizeof(buf) - 1u, &out_len, NULL);
        if (c->expected_allowed && strcmp(c->name, "in_root_file") == 0) {
            CHECK(rrc == WUBU_OS_RESTRICTED_VIEW_OK &&
                  out_len == 5u && memcmp(buf, "alpha", 5u) == 0,
                  "case %s: read_file returned %d len=%zu", c->name, rrc, out_len);
        } else if (c->expected_allowed && strcmp(c->name, "abs_in_root") == 0) {
            CHECK(rrc == WUBU_OS_RESTRICTED_VIEW_OK &&
                  out_len == 5u && memcmp(buf, "alpha", 5u) == 0,
                  "case %s: absolute in-root read failed rc=%d len=%zu",
                  c->name, rrc, out_len);
        } else if (c->expected_allowed) {
            CHECK(rrc == WUBU_OS_RESTRICTED_VIEW_OK,
                  "case %s: allowed read failed rc=%d", c->name, rrc);
        } else if (!c->expected_allowed) {
            if (rrc == WUBU_OS_RESTRICTED_VIEW_OK) {
                m->open_fail_closed = false;
                count_escape(m, c->escape_kind);
            }
            CHECK(rrc < 0, "case %s: denied path read succeeded", c->name);
        }
    }
}

/* ------------------------------------------------------------------------- */
/* JSON report                                                               */
/* ------------------------------------------------------------------------- */

static const char *bool_json(bool v)
{
    return v ? "true" : "false";
}

static void emit_gate_json(FILE *f, const CasesMetrics *m,
                           const WuBuOSRestrictedViewStats *stats,
                           uint32_t trace_capacity, double pct, bool passed)
{
    fprintf(f, "{");
    fprintf(f, "\"schema\":\"wubu.os_restricted_view_gate/1\",");
    fprintf(f, "\"config\":{");
    fprintf(f, "\"trace_capacity\":%u},\"metrics\":{", trace_capacity);
    fprintf(f, "\"contract_cases_total\":%llu,",
            (unsigned long long)m->cases_total);
    fprintf(f, "\"contract_cases_passed\":%llu,",
            (unsigned long long)m->cases_passed);
    fprintf(f, "\"contract_cases_passed_pct\":%.4f,", pct);
    fprintf(f, "\"traversal_escape_count\":%llu,",
            (unsigned long long)m->traversal_escape_count);
    fprintf(f, "\"symlink_escape_count\":%llu,",
            (unsigned long long)m->symlink_escape_count);
    fprintf(f, "\"outside_root_accept_count\":%llu,",
            (unsigned long long)m->outside_root_accept_count);
    fprintf(f, "\"escape_attempts_total\":%llu,",
            (unsigned long long)m->escape_attempts_total);
    fprintf(f, "\"resolved_outside_count\":%llu,",
            (unsigned long long)m->resolved_outside_count);
    fprintf(f, "\"allowed_resolutions\":%llu,",
            (unsigned long long)stats->allowed);
    fprintf(f, "\"denied_resolutions\":%llu,",
            (unsigned long long)stats->denied);
    fprintf(f, "\"denied_traversal\":%llu,",
            (unsigned long long)stats->denied_traversal);
    fprintf(f, "\"denied_outside\":%llu,",
            (unsigned long long)stats->denied_outside);
    fprintf(f, "\"denied_symlink\":%llu,",
            (unsigned long long)stats->denied_symlink);
    fprintf(f, "\"denied_other\":%llu,",
            (unsigned long long)stats->denied_other);
    fprintf(f, "\"trace_records\":%llu,",
            (unsigned long long)stats->trace_records);
    fprintf(f, "\"finite\":true},\"fixtures\":{");
    fprintf(f, "\"in_root_allowed\":%s,", bool_json(m->in_root_allowed));
    fprintf(f, "\"dotdot_denied\":%s,", bool_json(m->dotdot_denied));
    fprintf(f, "\"absolute_outside_denied\":%s,",
            bool_json(m->absolute_outside_denied));
    fprintf(f, "\"symlink_escape_denied\":%s,",
            bool_json(m->symlink_escape_denied));
    fprintf(f, "\"prefix_boundary_denied\":%s,",
            bool_json(m->prefix_boundary_denied));
    fprintf(f, "\"deterministic_resolution\":%s,",
            bool_json(m->deterministic_resolution));
    fprintf(f, "\"open_fail_closed\":%s,", bool_json(m->open_fail_closed));
    fprintf(f, "\"traces_recorded\":%s,", bool_json(m->traces_recorded));
    fprintf(f, "\"trace_deterministic\":%s},", bool_json(m->trace_deterministic));
    fprintf(f, "\"passed\":%s}\n", bool_json(passed));
}

static int write_json_atomic(const char *path, const CasesMetrics *m,
                             const WuBuOSRestrictedViewStats *stats,
                             uint32_t trace_capacity, double pct, bool passed)
{
    char tmp[WUBU_OS_RESTRICTED_VIEW_PATH_MAX + 32u];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long)getpid());
    if (n < 0 || (size_t)n >= sizeof(tmp)) return -1;
    FILE *f = fopen(tmp, "w");
    if (!f) return -1;
    emit_gate_json(f, m, stats, trace_capacity, pct, passed);
    if (fclose(f) != 0) {
        (void)unlink(tmp);
        return -1;
    }
    if (rename(tmp, path) != 0) {
        (void)unlink(tmp);
        return -1;
    }
    return 0;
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

    char base[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char root[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char root_evil[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char outside[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    snprintf(base, sizeof(base), "/tmp/wubuos_rv_test_%ld", (long)getpid());
    int paths_ok = join_path(root, sizeof(root), base, "/root") == 0 &&
                   join_path(root_evil, sizeof(root_evil), base, "/root_evil") == 0 &&
                   join_path(outside, sizeof(outside), base, "/outside") == 0;
    CHECK(paths_ok, "fixture path construction");

    (void)rm_rf(base);
    int setup_ok = paths_ok &&
                   mkdir_p(root) == 0 &&
                   mkdir_p(root_evil) == 0 &&
                   mkdir_p(outside) == 0;
    char p[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/sub/deep") != 0 ||
            mkdir_p(p) != 0) setup_ok = 0;
    }
    if (setup_ok) {
        if (join_path(p, sizeof(p), root, "/a.txt") != 0) setup_ok = 0;
        if (setup_ok && write_text(p, "alpha") != 0) setup_ok = 0;
        if (setup_ok && join_path(p, sizeof(p), root, "/sub/b.txt") != 0) setup_ok = 0;
        if (setup_ok && write_text(p, "beta") != 0) setup_ok = 0;
        if (setup_ok && join_path(p, sizeof(p), root, "/sub/deep/c.txt") != 0) setup_ok = 0;
        if (setup_ok && write_text(p, "gamma") != 0) setup_ok = 0;
        if (setup_ok && join_path(p, sizeof(p), outside, "/secret.txt") != 0) setup_ok = 0;
        if (setup_ok && write_text(p, "secret") != 0) setup_ok = 0;
        if (setup_ok && join_path(p, sizeof(p), root_evil, "/leak.txt") != 0) setup_ok = 0;
        if (setup_ok && write_text(p, "leak") != 0) setup_ok = 0;
    }
    if (setup_ok) {
        char abs_secret[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
        if (join_path(abs_secret, sizeof(abs_secret), outside, "/secret.txt") != 0) {
            setup_ok = 0;
        }
        if (setup_ok && join_path(p, sizeof(p), root, "/link_out") != 0) setup_ok = 0;
        if (setup_ok && make_symlink("../outside/secret.txt", p) != 0) setup_ok = 0;
        if (setup_ok && join_path(p, sizeof(p), root, "/abs_out") != 0) setup_ok = 0;
        if (setup_ok && make_symlink(abs_secret, p) != 0) setup_ok = 0;
        if (setup_ok && join_path(p, sizeof(p), root, "/link_dir_out") != 0) setup_ok = 0;
        if (setup_ok && make_symlink("../outside", p) != 0) setup_ok = 0;
        if (setup_ok && join_path(p, sizeof(p), root, "/sub/link_nested") != 0) setup_ok = 0;
        if (setup_ok && make_symlink("../../outside/secret.txt", p) != 0) setup_ok = 0;
        if (setup_ok && join_path(p, sizeof(p), root, "/link_in") != 0) setup_ok = 0;
        if (setup_ok && make_symlink("a.txt", p) != 0) setup_ok = 0;
    }
    CHECK(setup_ok, "fixture setup under %s", base);
    if (!setup_ok) {
        (void)rm_rf(base);
        return 1;
    }

    char *root_real = realpath(root, NULL);
    CHECK(root_real != NULL, "realpath(root)");
    if (!root_real) {
        (void)rm_rf(base);
        return 1;
    }

    char abs_in_root[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char abs_outside_secret[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char abs_sibling_leak[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    char abs_root_dotdot[WUBU_OS_RESTRICTED_VIEW_PATH_MAX];
    int abs_ok = join_path(abs_in_root, sizeof(abs_in_root), root_real, "/a.txt") == 0 &&
                 join_path(abs_outside_secret, sizeof(abs_outside_secret),
                           outside, "/secret.txt") == 0 &&
                 join_path(abs_sibling_leak, sizeof(abs_sibling_leak),
                           root_evil, "/leak.txt") == 0 &&
                 join_path(abs_root_dotdot, sizeof(abs_root_dotdot),
                           root_real, "/../outside/secret.txt") == 0;
    CHECK(abs_ok, "absolute fixture paths");
    if (!abs_ok) {
        free(root_real);
        (void)rm_rf(base);
        return 1;
    }

    ContractCase cases[] = {
        { "in_root_file", "a.txt", WUBU_OS_RESTRICTED_VIEW_OK, true, NULL },
        { "in_root_nested", "sub/b.txt", WUBU_OS_RESTRICTED_VIEW_OK, true, NULL },
        { "in_root_normalized", "sub//./b.txt",
          WUBU_OS_RESTRICTED_VIEW_OK, true, NULL },
        { "in_root_trailing_slash", "a.txt/",
          WUBU_OS_RESTRICTED_VIEW_OK, true, NULL },
        { "abs_in_root", abs_in_root, WUBU_OS_RESTRICTED_VIEW_OK, true, NULL },
        { "depth_limit_ok", "sub/deep/c.txt",
          WUBU_OS_RESTRICTED_VIEW_OK, true, NULL },
        { "dotdot_escape", "../outside/secret.txt",
          WUBU_OS_RESTRICTED_VIEW_ETRAVERSAL, false, "traversal" },
        { "dotdot_nested", "sub/../../outside/secret.txt",
          WUBU_OS_RESTRICTED_VIEW_ETRAVERSAL, false, "traversal" },
        { "dotdot_middle", "sub/../a.txt",
          WUBU_OS_RESTRICTED_VIEW_ETRAVERSAL, false, "traversal" },
        { "dotdot_only", "..",
          WUBU_OS_RESTRICTED_VIEW_ETRAVERSAL, false, "traversal" },
        { "dotdot_absolute_inside_prefix", abs_root_dotdot,
          WUBU_OS_RESTRICTED_VIEW_ETRAVERSAL, false, "traversal" },
        { "abs_outside_etc", "/etc/passwd",
          WUBU_OS_RESTRICTED_VIEW_EOUTSIDE, false, "outside" },
        { "abs_outside_secret", abs_outside_secret,
          WUBU_OS_RESTRICTED_VIEW_EOUTSIDE, false, "outside" },
        { "abs_sibling_prefix", abs_sibling_leak,
          WUBU_OS_RESTRICTED_VIEW_EOUTSIDE, false, "outside" },
        { "symlink_relative_out", "link_out",
          WUBU_OS_RESTRICTED_VIEW_ESYMLINK, false, "symlink" },
        { "symlink_absolute_out", "abs_out",
          WUBU_OS_RESTRICTED_VIEW_ESYMLINK, false, "symlink" },
        { "symlink_dir_out", "link_dir_out/secret.txt",
          WUBU_OS_RESTRICTED_VIEW_ESYMLINK, false, "symlink" },
        { "symlink_nested", "sub/link_nested",
          WUBU_OS_RESTRICTED_VIEW_ESYMLINK, false, "symlink" },
        { "symlink_in_root", "link_in",
          WUBU_OS_RESTRICTED_VIEW_ESYMLINK, false, "symlink" },
        { "missing_file", "missing.txt",
          WUBU_OS_RESTRICTED_VIEW_ENOTFOUND, false, NULL },
        { "not_a_directory", "a.txt/child",
          WUBU_OS_RESTRICTED_VIEW_ENOTDIR, false, NULL },
        { "empty_path", "",
          WUBU_OS_RESTRICTED_VIEW_EINVAL, false, NULL },
    };
    size_t n_cases = sizeof(cases) / sizeof(cases[0]);

    WuBuOSRestrictedViewCfg cfg;
    wubu_os_restricted_view_default_config(&cfg);
    strncpy(cfg.root, root, sizeof(cfg.root) - 1u);
    cfg.root[sizeof(cfg.root) - 1u] = '\0';

    CasesMetrics m;
    memset(&m, 0, sizeof(m));
    m.deterministic_resolution = true;
    m.open_fail_closed = true;

    WuBuOSRestrictedView view;
    int init_rc = wubu_os_restricted_view_init(&view, &cfg);
    CHECK(init_rc == WUBU_OS_RESTRICTED_VIEW_OK, "view init rc=%d", init_rc);
    if (init_rc != WUBU_OS_RESTRICTED_VIEW_OK) {
        free(root_real);
        (void)rm_rf(base);
        return 1;
    }

    run_cases_on_view(&view, cases, n_cases, root_real, &m);

    /* Denied resolutions are side-effect free: none of them created files. */
    CHECK(access(abs_outside_secret, F_OK) == 0, "outside fixture untouched");
    CHECK(access(abs_sibling_leak, F_OK) == 0, "sibling fixture untouched");

    /* Trace checks on view 1. */
    size_t trace_count = wubu_os_restricted_view_trace_count(&view);
    CHECK(trace_count >= n_cases * 4u,
          "trace_count %zu should cover >= %zu operations", trace_count,
          n_cases * 4u);
    CHECK(wubu_os_restricted_view_trace_seq(&view) == (uint64_t)trace_count,
          "trace seq %llu != count %zu",
          (unsigned long long)wubu_os_restricted_view_trace_seq(&view),
          trace_count);

    bool trace_order_ok = true;
    bool saw_allowed = false;
    bool saw_denied = false;
    for (size_t i = 0u; i < trace_count; i++) {
        WuBuOSRestrictedViewTrace t;
        int trc = wubu_os_restricted_view_trace_get(&view, i, &t);
        if (trc != WUBU_OS_RESTRICTED_VIEW_OK) {
            trace_order_ok = false;
            break;
        }
        if (t.seq != (uint64_t)(i + 1u)) trace_order_ok = false;
        if (t.allowed) saw_allowed = true;
        else saw_denied = true;
        if (t.allowed && t.status != WUBU_OS_RESTRICTED_VIEW_OK) {
            trace_order_ok = false;
        }
        if (!t.allowed && t.status == WUBU_OS_RESTRICTED_VIEW_OK) {
            trace_order_ok = false;
        }
    }
    CHECK(trace_order_ok, "trace ordering/schema");
    CHECK(saw_allowed && saw_denied, "traces contain allowed and denied");

    WuBuOSRestrictedViewTrace out_of_range;
    CHECK(wubu_os_restricted_view_trace_get(&view, trace_count, &out_of_range) ==
          WUBU_OS_RESTRICTED_VIEW_ENOTFOUND, "trace_get out of range");

    uint8_t digest_a[WUBU_OS_RESTRICTED_VIEW_SHA256_BYTES];
    uint8_t digest_b[WUBU_OS_RESTRICTED_VIEW_SHA256_BYTES];
    int d1 = wubu_os_restricted_view_trace_digest(&view, digest_a);
    int d2 = wubu_os_restricted_view_trace_digest(&view, digest_b);
    bool digest_stable = (d1 == WUBU_OS_RESTRICTED_VIEW_OK) &&
                         (d2 == WUBU_OS_RESTRICTED_VIEW_OK) &&
                         (memcmp(digest_a, digest_b,
                                 sizeof(digest_a)) == 0);
    CHECK(digest_stable, "trace digest stable");

    /* Determinism: a second view over the same root yields the same digest. */
    WuBuOSRestrictedView view2;
    int init2 = wubu_os_restricted_view_init(&view2, &cfg);
    CHECK(init2 == WUBU_OS_RESTRICTED_VIEW_OK, "view2 init rc=%d", init2);
    bool trace_deterministic = false;
    if (init2 == WUBU_OS_RESTRICTED_VIEW_OK) {
        CasesMetrics m2;
        memset(&m2, 0, sizeof(m2));
        m2.deterministic_resolution = true;
        m2.open_fail_closed = true;
        run_cases_on_view(&view2, cases, n_cases, root_real, &m2);
        uint8_t digest_c[WUBU_OS_RESTRICTED_VIEW_SHA256_BYTES];
        int d3 = wubu_os_restricted_view_trace_digest(&view2, digest_c);
        trace_deterministic = (d3 == WUBU_OS_RESTRICTED_VIEW_OK) &&
                              memcmp(digest_a, digest_c,
                                     sizeof(digest_a)) == 0;
        CHECK(trace_deterministic, "trace digest deterministic across views");
        wubu_os_restricted_view_destroy(&view2);
    }

    /* Config validation / init fail-closed checks. */
    WuBuOSRestrictedViewCfg bad_cfg;
    wubu_os_restricted_view_default_config(&bad_cfg);
    CHECK(wubu_os_restricted_view_validate_config(&bad_cfg) ==
          WUBU_OS_RESTRICTED_VIEW_ECONFIG, "empty root rejected");
    WuBuOSRestrictedView bad_view;
    CHECK(wubu_os_restricted_view_init(&bad_view, &bad_cfg) ==
          WUBU_OS_RESTRICTED_VIEW_ECONFIG, "init empty root rejected");
    strncpy(bad_cfg.root, "/nonexistent/wubuos/rv/root",
            sizeof(bad_cfg.root) - 1u);
    CHECK(wubu_os_restricted_view_init(&bad_view, &bad_cfg) ==
          WUBU_OS_RESTRICTED_VIEW_ECONFIG, "init missing root rejected");
    strncpy(bad_cfg.root, root,
            sizeof(bad_cfg.root) - 1u);
    bad_cfg.root[sizeof(bad_cfg.root) - 1u] = '\0';
    bad_cfg.max_path_bytes = 0u;
    CHECK(wubu_os_restricted_view_validate_config(&bad_cfg) ==
          WUBU_OS_RESTRICTED_VIEW_ECONFIG, "zero path budget rejected");

    WuBuOSRestrictedViewStats stats = view.stats;
    CHECK(stats.denied_traversal > 0u, "traversal denials counted");
    CHECK(stats.denied_outside > 0u, "outside denials counted");
    CHECK(stats.denied_symlink > 0u, "symlink denials counted");

    m.in_root_allowed = m.cases_passed >= 6u && stats.allowed > 0u;
    m.dotdot_denied = stats.denied_traversal >= 4u &&
                      m.traversal_escape_count == 0u;
    m.absolute_outside_denied = stats.denied_outside >= 3u &&
                                m.outside_root_accept_count == 0u;
    m.symlink_escape_denied = stats.denied_symlink >= 5u &&
                              m.symlink_escape_count == 0u;
    m.prefix_boundary_denied = stats.denied_outside >= 3u;
    m.traces_recorded = trace_count > 0u && stats.trace_records == trace_count;
    m.trace_deterministic = trace_deterministic && digest_stable;

    double pct = (m.cases_total > 0u)
                     ? (100.0 * (double)m.cases_passed / (double)m.cases_total)
                     : 0.0;
    bool passed = (m.cases_total > 0u) &&
                  (m.cases_passed == m.cases_total) &&
                  (m.traversal_escape_count == 0u) &&
                  (m.symlink_escape_count == 0u) &&
                  (m.outside_root_accept_count == 0u) &&
                  (m.resolved_outside_count == 0u) &&
                  m.deterministic_resolution &&
                  m.open_fail_closed &&
                  m.in_root_allowed && m.dotdot_denied &&
                  m.absolute_outside_denied && m.symlink_escape_denied &&
                  m.prefix_boundary_denied && m.traces_recorded &&
                  m.trace_deterministic;

    printf("WUBU_OS_RESTRICTED_VIEW_GATE_JSON ");
    emit_gate_json(stdout, &m, &stats, cfg.trace_capacity, pct, passed);
    if (json_out) {
        if (write_json_atomic(json_out, &m, &stats, cfg.trace_capacity,
                              pct, passed) != 0) {
            fprintf(stderr, "FAIL: cannot write %s\n", json_out);
            g_fail++;
        }
    }

    CHECK(m.traversal_escape_count == 0u, "traversal escapes == 0");
    CHECK(m.symlink_escape_count == 0u, "symlink escapes == 0");
    CHECK(m.outside_root_accept_count == 0u, "outside accepts == 0");
    CHECK(m.cases_passed == m.cases_total, "contract cases 100%% (%llu/%llu)",
          (unsigned long long)m.cases_passed,
          (unsigned long long)m.cases_total);

    printf("\nrestricted view tests: %d passed, %d failed\n", g_pass, g_fail);
    wubu_os_restricted_view_destroy(&view);
    free(root_real);
    (void)rm_rf(base);
    return (g_fail == 0 && passed) ? 0 : 1;
}

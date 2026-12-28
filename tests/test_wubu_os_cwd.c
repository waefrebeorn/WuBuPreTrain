/*
 * test_wubu_os_cwd.c -- Contract suite for WuBuOS working-directory confinement.
 *
 * Covers:
 *   - config validation and fail-closed init (missing / non-directory view)
 *   - chdir inside the allowed view (relative, absolute, parent within view)
 *   - chdir outside the view fails closed and leaves the cwd untouched
 *   - chdir through a symlink that escapes the view fails closed; in-view
 *     symlinks are allowed
 *   - child-launch working directories outside the view fail closed
 *   - bounded, ordered, deterministic decision trace + NDJSON journal export
 *   - built-in contract runner shared with the gate script
 *
 * Emits a WUBU_OS_CWD_GATE_JSON report consumed by
 * scripts/wubu_os_cwd_gate.py.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_cwd.h"

#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static int g_contract_total = 0;
static int g_contract_passed = 0;
static int g_determinism_diffs = 0;
static uint64_t g_trace_digest = 0u;

#define CHECK(cond, msg) do { \
    g_contract_total++; \
    if (cond) { \
        g_pass++; \
        g_contract_passed++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d] %s\n", __func__, __LINE__, msg); \
    } \
} while (0)

static int mkdir_p(const char *path)
{
    char tmp[WUBU_OS_CWD_PATH_MAX];
    size_t len = strlen(path);
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return (errno == ENOENT) ? 0 : -1;
    if (!S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode)) return unlink(path);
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
        if (rm_rf(child) != 0) rc = -1;
    }
    closedir(dir);
    if (rmdir(path) != 0) rc = -1;
    return rc;
}

static void join_path(char *out, size_t cap, const char *a, const char *b)
{
    size_t al = strlen(a);
    size_t bl = strlen(b);
    if (al + 1u + bl + 1u > cap) {
        if (cap > 0u) out[0] = '\0';
        return;
    }
    memcpy(out, a, al);
    out[al] = '/';
    memcpy(out + al + 1u, b, bl);
    out[al + bl + 1u] = '\0';
}

static void make_test_dir(char *out, size_t cap, const char *label)
{
    int n = snprintf(out, cap, "/tmp/wubuos_cwd_%s_%ld", label, (long)getpid());
    (void)n;
    (void)rm_rf(out);
    (void)mkdir_p(out);
}

static uint64_t count_lines(const char *path)
{
    uint64_t lines = 0u;
    FILE *f = fopen(path, "r");
    if (!f) return 0u;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1u, sizeof(buf), f)) > 0u) {
        for (size_t i = 0u; i < n; i++) {
            if (buf[i] == '\n') lines++;
        }
    }
    fclose(f);
    return lines;
}

static void make_journal_path(char *out, size_t cap, const char *root,
                              const char *name)
{
    join_path(out, cap, root, name);
    (void)unlink(out);
}

static void test_config_and_init(void)
{
    printf("[Test 1] config validation and fail-closed init\n");
    WuBuOSCwdCfg cfg;
    wubu_os_cwd_default_config(&cfg);
    CHECK(cfg.trace_capacity >= 1u, "default trace capacity is positive");
    CHECK(wubu_os_cwd_validate_config(&cfg) == WUBU_OS_CWD_OK, "default cfg valid");

    WuBuOSCwdCfg bad = cfg;
    bad.trace_capacity = 0u;
    CHECK(wubu_os_cwd_validate_config(&bad) != WUBU_OS_CWD_OK,
          "zero trace capacity rejected");
    bad = cfg;
    bad.journal_enabled = true;
    bad.journal_path[0] = '\0';
    CHECK(wubu_os_cwd_validate_config(&bad) != WUBU_OS_CWD_OK,
          "journal without path rejected");

    char base[WUBU_OS_CWD_PATH_MAX];
    char view[WUBU_OS_CWD_PATH_MAX];
    char alpha[WUBU_OS_CWD_PATH_MAX];
    char not_dir[WUBU_OS_CWD_PATH_MAX];
    make_test_dir(base, sizeof(base), "init");
    join_path(view, sizeof(view), base, "view");
    join_path(alpha, sizeof(alpha), view, "alpha");
    join_path(not_dir, sizeof(not_dir), base, "not_dir");
    CHECK(mkdir_p(alpha) == 0, "create view tree");
    FILE *f = fopen(not_dir, "w");
    if (f) fclose(f);

    WuBuOSCwdSession s;
    CHECK(wubu_os_cwd_init(&s, &cfg, "/tmp/wubuos_cwd_does_not_exist_xyz") !=
          WUBU_OS_CWD_OK, "missing view rejected");
    CHECK(wubu_os_cwd_init(&s, &cfg, not_dir) == WUBU_OS_CWD_ENOTDIR,
          "file as view rejected");

    char view_dot[WUBU_OS_CWD_PATH_MAX];
    join_path(view_dot, sizeof(view_dot), view, ".");
    CHECK(wubu_os_cwd_init(&s, &cfg, view_dot) == WUBU_OS_CWD_OK,
          "view with trailing dot initializes");
    char root_out[WUBU_OS_CWD_PATH_MAX];
    CHECK(wubu_os_cwd_view_root(&s, root_out, sizeof(root_out)) ==
          WUBU_OS_CWD_OK && strcmp(root_out, view) == 0,
          "view root canonicalized");
    char cwd_out[WUBU_OS_CWD_PATH_MAX];
    CHECK(wubu_os_cwd_getcwd(&s, cwd_out, sizeof(cwd_out)) == WUBU_OS_CWD_OK &&
          strcmp(cwd_out, view) == 0, "initial cwd is view root");
    CHECK(wubu_os_cwd_trace_count(&s) == 0u, "initial trace empty");
    wubu_os_cwd_destroy(&s);

    (void)rm_rf(base);
}

static void test_chdir_inside(void)
{
    printf("[Test 2] chdir inside the allowed view\n");
    char base[WUBU_OS_CWD_PATH_MAX];
    char view[WUBU_OS_CWD_PATH_MAX];
    char alpha[WUBU_OS_CWD_PATH_MAX];
    char nested[WUBU_OS_CWD_PATH_MAX];
    make_test_dir(base, sizeof(base), "inside");
    join_path(view, sizeof(view), base, "view");
    join_path(alpha, sizeof(alpha), view, "alpha");
    join_path(nested, sizeof(nested), alpha, "nested");
    CHECK(mkdir_p(nested) == 0, "create view tree");

    WuBuOSCwdCfg cfg;
    wubu_os_cwd_default_config(&cfg);
    WuBuOSCwdSession s;
    CHECK(wubu_os_cwd_init(&s, &cfg, view) == WUBU_OS_CWD_OK, "init ok");

    WuBuOSCwdDecision d;
    char cwd_out[WUBU_OS_CWD_PATH_MAX];
    CHECK(wubu_os_cwd_chdir(&s, "alpha", &d) == WUBU_OS_CWD_OK &&
          d.verdict == WUBU_OS_CWD_VERDICT_ALLOW &&
          d.reason == WUBU_OS_CWD_REASON_INSIDE, "relative chdir allowed");
    CHECK(wubu_os_cwd_getcwd(&s, cwd_out, sizeof(cwd_out)) == WUBU_OS_CWD_OK &&
          strcmp(cwd_out, alpha) == 0, "cwd moved to alpha");
    CHECK(wubu_os_cwd_chdir(&s, "nested", NULL) == WUBU_OS_CWD_OK,
          "nested relative chdir allowed");
    CHECK(wubu_os_cwd_chdir(&s, "..", NULL) == WUBU_OS_CWD_OK,
          "parent inside view allowed");
    CHECK(wubu_os_cwd_getcwd(&s, cwd_out, sizeof(cwd_out)) == WUBU_OS_CWD_OK &&
          strcmp(cwd_out, alpha) == 0, "cwd back at alpha");
    CHECK(wubu_os_cwd_chdir(&s, nested, NULL) == WUBU_OS_CWD_OK,
          "absolute chdir inside view allowed");
    CHECK(wubu_os_cwd_chdir(&s, ".", NULL) == WUBU_OS_CWD_OK,
          "dot chdir allowed");
    CHECK(wubu_os_cwd_getcwd(&s, cwd_out, sizeof(cwd_out)) == WUBU_OS_CWD_OK &&
          strcmp(cwd_out, nested) == 0, "cwd at nested");

    WuBuOSCwdStats st;
    wubu_os_cwd_stats(&s, &st);
    CHECK(st.chdir_allowed == 5u && st.chdir_denied == 0u, "allow stats tracked");
    CHECK(wubu_os_cwd_trace_count(&s) == 5u, "five decisions recorded");
    if (g_trace_digest == 0u) g_trace_digest = wubu_os_cwd_trace_digest(&s);
    CHECK(wubu_os_cwd_trace_digest(&s) != 0u, "trace digest nonzero");

    wubu_os_cwd_destroy(&s);
    (void)rm_rf(base);
}

static void test_chdir_outside(void)
{
    printf("[Test 3] chdir outside the view fails closed\n");
    char base[WUBU_OS_CWD_PATH_MAX];
    char view[WUBU_OS_CWD_PATH_MAX];
    char alpha[WUBU_OS_CWD_PATH_MAX];
    char outside[WUBU_OS_CWD_PATH_MAX];
    make_test_dir(base, sizeof(base), "outside");
    join_path(view, sizeof(view), base, "view");
    join_path(alpha, sizeof(alpha), view, "alpha");
    join_path(outside, sizeof(outside), base, "outside");
    CHECK(mkdir_p(alpha) == 0 && mkdir_p(outside) == 0, "create dirs");

    WuBuOSCwdCfg cfg;
    wubu_os_cwd_default_config(&cfg);
    WuBuOSCwdSession s;
    CHECK(wubu_os_cwd_init(&s, &cfg, view) == WUBU_OS_CWD_OK, "init ok");

    WuBuOSCwdDecision d;
    char cwd_out[WUBU_OS_CWD_PATH_MAX];
    int r1 = wubu_os_cwd_chdir(&s, "..", &d);
    CHECK(r1 != WUBU_OS_CWD_OK && d.verdict == WUBU_OS_CWD_VERDICT_DENY &&
          d.reason == WUBU_OS_CWD_REASON_OUTSIDE, "dot-dot escape denied");
    int r2 = wubu_os_cwd_chdir(&s, outside, &d);
    CHECK(r2 != WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_OUTSIDE,
          "absolute outside dir denied");
    int r3 = wubu_os_cwd_chdir(&s, "/", &d);
    CHECK(r3 != WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_OUTSIDE,
          "root outside view denied");
    int r4 = wubu_os_cwd_chdir(&s, "alpha/../../outside", &d);
    CHECK(r4 != WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_OUTSIDE,
          "nested climb escape denied");
    CHECK(wubu_os_cwd_getcwd(&s, cwd_out, sizeof(cwd_out)) == WUBU_OS_CWD_OK &&
          strcmp(cwd_out, view) == 0, "cwd unchanged after denials");
    int r5 = wubu_os_cwd_chdir(&s, NULL, &d);
    CHECK(r5 == WUBU_OS_CWD_EINVAL && d.reason == WUBU_OS_CWD_REASON_INVALID,
          "NULL path invalid");

    WuBuOSCwdStats st;
    wubu_os_cwd_stats(&s, &st);
    CHECK(st.chdir_denied == 5u && st.outside_denied == 4u &&
          st.invalid_denied == 1u, "deny stats tracked");

    wubu_os_cwd_destroy(&s);
    (void)rm_rf(base);
}

static void test_symlink_escape(void)
{
    printf("[Test 4] symlink escape rejected, in-view symlink allowed\n");
    char base[WUBU_OS_CWD_PATH_MAX];
    char view[WUBU_OS_CWD_PATH_MAX];
    char alpha[WUBU_OS_CWD_PATH_MAX];
    char outside[WUBU_OS_CWD_PATH_MAX];
    char escape_link[WUBU_OS_CWD_PATH_MAX];
    char inside_link[WUBU_OS_CWD_PATH_MAX];
    char dangling[WUBU_OS_CWD_PATH_MAX];
    make_test_dir(base, sizeof(base), "symlink");
    join_path(view, sizeof(view), base, "view");
    join_path(alpha, sizeof(alpha), view, "alpha");
    join_path(outside, sizeof(outside), base, "outside");
    join_path(escape_link, sizeof(escape_link), view, "escape_link");
    join_path(inside_link, sizeof(inside_link), view, "inside_link");
    join_path(dangling, sizeof(dangling), view, "dangling_link");
    CHECK(mkdir_p(alpha) == 0 && mkdir_p(outside) == 0, "create dirs");
    CHECK(symlink(outside, escape_link) == 0, "escape symlink created");
    CHECK(symlink(alpha, inside_link) == 0, "inside symlink created");
    CHECK(symlink("/tmp/wubuos_cwd_nonexistent_target", dangling) == 0,
          "dangling symlink created");

    WuBuOSCwdCfg cfg;
    wubu_os_cwd_default_config(&cfg);
    WuBuOSCwdSession s;
    CHECK(wubu_os_cwd_init(&s, &cfg, view) == WUBU_OS_CWD_OK, "init ok");

    WuBuOSCwdDecision d;
    char cwd_out[WUBU_OS_CWD_PATH_MAX];
    int r1 = wubu_os_cwd_chdir(&s, escape_link, &d);
    CHECK(r1 != WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_SYMLINK_ESCAPE,
          "symlink escape denied with reason");
    int r2 = wubu_os_cwd_chdir(&s, "escape_link", &d);
    CHECK(r2 != WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_SYMLINK_ESCAPE,
          "relative symlink escape denied");
    CHECK(wubu_os_cwd_getcwd(&s, cwd_out, sizeof(cwd_out)) == WUBU_OS_CWD_OK &&
          strcmp(cwd_out, view) == 0, "cwd unchanged after symlink escape");
    int r3 = wubu_os_cwd_chdir(&s, inside_link, &d);
    CHECK(r3 == WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_INSIDE,
          "in-view symlink allowed");
    CHECK(wubu_os_cwd_getcwd(&s, cwd_out, sizeof(cwd_out)) == WUBU_OS_CWD_OK &&
          strcmp(cwd_out, alpha) == 0, "cwd follows in-view symlink");
    int r4 = wubu_os_cwd_chdir(&s, dangling, &d);
    CHECK(r4 != WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_MISSING,
          "dangling symlink denied");

    WuBuOSCwdStats st;
    wubu_os_cwd_stats(&s, &st);
    CHECK(st.symlink_escape_denied == 2u, "symlink escape stat tracked");

    wubu_os_cwd_destroy(&s);
    (void)rm_rf(base);
}

static void test_launch_check(void)
{
    printf("[Test 5] launch cwd confinement\n");
    char base[WUBU_OS_CWD_PATH_MAX];
    char view[WUBU_OS_CWD_PATH_MAX];
    char alpha[WUBU_OS_CWD_PATH_MAX];
    char outside[WUBU_OS_CWD_PATH_MAX];
    char escape_link[WUBU_OS_CWD_PATH_MAX];
    char not_dir[WUBU_OS_CWD_PATH_MAX];
    make_test_dir(base, sizeof(base), "launch");
    join_path(view, sizeof(view), base, "view");
    join_path(alpha, sizeof(alpha), view, "alpha");
    join_path(outside, sizeof(outside), base, "outside");
    join_path(escape_link, sizeof(escape_link), view, "escape_link");
    join_path(not_dir, sizeof(not_dir), view, "not_dir");
    CHECK(mkdir_p(alpha) == 0 && mkdir_p(outside) == 0, "create dirs");
    CHECK(symlink(outside, escape_link) == 0, "escape symlink created");
    FILE *f = fopen(not_dir, "w");
    if (f) fclose(f);

    WuBuOSCwdCfg cfg;
    wubu_os_cwd_default_config(&cfg);
    WuBuOSCwdSession s;
    CHECK(wubu_os_cwd_init(&s, &cfg, view) == WUBU_OS_CWD_OK, "init ok");

    WuBuOSCwdDecision d;
    int l1 = wubu_os_cwd_launch_check(&s, outside, &d);
    CHECK(l1 != WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_OUTSIDE,
          "outside launch denied");
    int l2 = wubu_os_cwd_launch_check(&s, escape_link, &d);
    CHECK(l2 != WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_SYMLINK_ESCAPE,
          "symlink escape launch denied");
    int l3 = wubu_os_cwd_launch_check(&s, "alpha", &d);
    CHECK(l3 == WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_INSIDE,
          "inside launch allowed");
    int l4 = wubu_os_cwd_launch_check(&s, NULL, &d);
    CHECK(l4 == WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_INSIDE,
          "inherited launch cwd allowed");
    int l5 = wubu_os_cwd_launch_check(&s, not_dir, &d);
    CHECK(l5 != WUBU_OS_CWD_OK && d.reason == WUBU_OS_CWD_REASON_NOT_DIRECTORY,
          "non-directory launch denied");

    char cwd_out[WUBU_OS_CWD_PATH_MAX];
    CHECK(wubu_os_cwd_getcwd(&s, cwd_out, sizeof(cwd_out)) == WUBU_OS_CWD_OK &&
          strcmp(cwd_out, view) == 0, "launch checks do not move cwd");
    WuBuOSCwdStats st;
    wubu_os_cwd_stats(&s, &st);
    CHECK(st.launch_denied == 3u && st.launch_allowed == 2u &&
          st.outside_launch_denied == 2u, "launch stats tracked");

    wubu_os_cwd_destroy(&s);
    (void)rm_rf(base);
}

static void test_trace_determinism_and_journal(void)
{
    printf("[Test 6] trace determinism, ring bound, journal\n");
    char base[WUBU_OS_CWD_PATH_MAX];
    char view[WUBU_OS_CWD_PATH_MAX];
    char alpha[WUBU_OS_CWD_PATH_MAX];
    char outside[WUBU_OS_CWD_PATH_MAX];
    char journal[WUBU_OS_CWD_PATH_MAX];
    char export_path[WUBU_OS_CWD_PATH_MAX];
    char status_path[WUBU_OS_CWD_PATH_MAX];
    make_test_dir(base, sizeof(base), "trace");
    join_path(view, sizeof(view), base, "view");
    join_path(alpha, sizeof(alpha), view, "alpha");
    join_path(outside, sizeof(outside), base, "outside");
    CHECK(mkdir_p(alpha) == 0 && mkdir_p(outside) == 0, "create dirs");
    make_journal_path(journal, sizeof(journal), base, "trace.ndjson");
    make_journal_path(export_path, sizeof(export_path), base, "export.ndjson");
    make_journal_path(status_path, sizeof(status_path), base, "status.json");

    WuBuOSCwdCfg cfg;
    wubu_os_cwd_default_config(&cfg);
    cfg.trace_capacity = 3u;
    cfg.journal_enabled = true;
    cfg.sync_on_write = true;
    (void)snprintf(cfg.journal_path, sizeof(cfg.journal_path), "%s", journal);

    WuBuOSCwdSession s;
    CHECK(wubu_os_cwd_init(&s, &cfg, view) == WUBU_OS_CWD_OK, "init ok");

    CHECK(wubu_os_cwd_chdir(&s, "alpha", NULL) == WUBU_OS_CWD_OK, "op1 allow");
    CHECK(wubu_os_cwd_chdir(&s, "..", NULL) == WUBU_OS_CWD_OK, "op2 allow");
    CHECK(wubu_os_cwd_chdir(&s, "../..", NULL) != WUBU_OS_CWD_OK,
          "op3 deny");
    CHECK(wubu_os_cwd_launch_check(&s, outside, NULL) != WUBU_OS_CWD_OK,
          "op4 deny");
    CHECK(wubu_os_cwd_chdir(&s, alpha, NULL) == WUBU_OS_CWD_OK, "op5 allow");

    CHECK(wubu_os_cwd_trace_count(&s) == 3u, "trace ring bounded to capacity");
    const WuBuOSCwdDecision *d0 = wubu_os_cwd_trace_get(&s, 0u);
    const WuBuOSCwdDecision *d2 = wubu_os_cwd_trace_get(&s, 2u);
    CHECK(d0 != NULL && d0->seq == 3u, "oldest retained seq is 3");
    CHECK(d2 != NULL && d2->seq == 5u, "newest retained seq is 5");
    CHECK(wubu_os_cwd_trace_get(&s, 3u) == NULL, "out-of-range trace is NULL");

    CHECK(count_lines(journal) == 5u, "journal has one line per decision");
    CHECK(wubu_os_cwd_export_trace_jsonl(&s, export_path) == WUBU_OS_CWD_OK,
          "trace export ok");
    CHECK(count_lines(export_path) == 3u, "export writes retained trace");

    FILE *sf = fopen(status_path, "w");
    CHECK(sf != NULL, "status file opened");
    if (sf) {
        CHECK(wubu_os_cwd_status_json(&s, sf) == WUBU_OS_CWD_OK,
              "status json emitted");
        fclose(sf);
    }
    CHECK(count_lines(status_path) == 1u, "status json is one line");

    uint64_t digest_a = wubu_os_cwd_trace_digest(&s);
    wubu_os_cwd_destroy(&s);

    /* Same sequence on a fresh session yields an identical chain digest. */
    WuBuOSCwdCfg cfg_b = cfg;
    cfg_b.journal_enabled = false;
    cfg_b.journal_path[0] = '\0';
    WuBuOSCwdSession sb;
    CHECK(wubu_os_cwd_init(&sb, &cfg_b, view) == WUBU_OS_CWD_OK, "init b ok");
    (void)wubu_os_cwd_chdir(&sb, "alpha", NULL);
    (void)wubu_os_cwd_chdir(&sb, "..", NULL);
    (void)wubu_os_cwd_chdir(&sb, "../..", NULL);
    (void)wubu_os_cwd_launch_check(&sb, outside, NULL);
    (void)wubu_os_cwd_chdir(&sb, alpha, NULL);
    uint64_t digest_b = wubu_os_cwd_trace_digest(&sb);
    if (digest_a != digest_b) g_determinism_diffs++;
    CHECK(digest_a != 0u && digest_a == digest_b, "trace digest deterministic");
    wubu_os_cwd_destroy(&sb);

    (void)rm_rf(base);
}

static void test_builtin_contract(void)
{
    printf("[Test 7] built-in contract runner\n");
    char base[WUBU_OS_CWD_PATH_MAX];
    make_test_dir(base, sizeof(base), "contract");
    WuBuOSCwdContractReport rep;
    int rc = wubu_os_cwd_run_contract(base, &rep);
    CHECK(rc == WUBU_OS_CWD_OK && rep.all_passed, "contract runner passes");
    CHECK(rep.outside_cwd_accept_count == 0u, "outside_cwd_accept_count == 0");
    CHECK(rep.symlink_escape_cwd_accept_count == 0u,
          "symlink_escape_cwd_accept_count == 0");
    CHECK(rep.outside_launch_cwd_accept_count == 0u,
          "outside_launch_cwd_accept_count == 0");
    CHECK(rep.contract_cases_total > 0u &&
          rep.contract_cases_passed == rep.contract_cases_total,
          "contract cases 100%%");
    (void)rm_rf(base);
}

int main(void)
{
    test_config_and_init();
    test_chdir_inside();
    test_chdir_outside();
    test_symlink_escape();
    test_launch_check();
    test_trace_determinism_and_journal();
    test_builtin_contract();

    WuBuOSCwdContractReport rep;
    int rc = wubu_os_cwd_run_contract("/tmp", &rep);
    unsigned long long accepted = (rc == WUBU_OS_CWD_OK) ? 1u : 0u;

    printf("WUBU_OS_CWD_GATE_JSON {"
           "\"schema\":\"wubu.os_cwd_gate/1\","
           "\"unit_passed\":%d,\"unit_failures\":%d,"
           "\"outside_cwd_accept_count\":%llu,"
           "\"symlink_escape_cwd_accept_count\":%llu,"
           "\"outside_launch_cwd_accept_count\":%llu,"
           "\"contract_cases_passed\":%d,"
           "\"contract_cases_total\":%d,"
           "\"determinism_diffs\":%d,"
           "\"trace_digest\":%llu,"
           "\"contract_ok\":%s}\n",
           g_pass, g_fail,
           (unsigned long long)rep.outside_cwd_accept_count,
           (unsigned long long)rep.symlink_escape_cwd_accept_count,
           (unsigned long long)rep.outside_launch_cwd_accept_count,
           g_contract_passed,
           g_contract_total,
           g_determinism_diffs,
           (unsigned long long)g_trace_digest,
           accepted ? "true" : "false");

    printf("wubu_os_cwd tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
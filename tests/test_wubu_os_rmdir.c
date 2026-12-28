/*
 * test_wubu_os_rmdir.c -- Contract suite for the WuBuOS directory removal
 * policy (wubuos harness-mediated rmdir).
 *
 * Covers:
 *   - allow removal of an owned, empty directory inside the allowed view
 *   - fail closed for a directory outside the view (absolute and "..")
 *   - fail closed for another task's directory
 *   - fail closed for a non-empty directory (contents preserved)
 *   - fail closed for symlink escape, unowned directory and missing target
 *   - deterministic decision trace + canonical JSONL export + journal counts
 *
 * Emits a WUBU_OS_RMDIR_GATE_JSON report consumed by
 * scripts/wubu_os_rmdir_gate.py.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_rmdir.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static int g_checks = 0;
static int g_fail = 0;
static uint32_t g_contract_total = 0;
static uint32_t g_contract_passed = 0;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    g_checks++;
    if (cond) {
        g_contract_passed++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static int path_join(char *out, size_t cap, const char *a, const char *b)
{
    int n = snprintf(out, cap, "%s/%s", a, b);
    if (n < 0 || (size_t)n >= cap) return -1;
    return 0;
}

static bool path_exists(const char *path)
{
    struct stat st;
    return lstat(path, &st) == 0;
}

static int touch_file(const char *path)
{
    int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) return -1;
    const char payload[] = "seed\n";
    ssize_t n = write(fd, payload, sizeof(payload) - 1u);
    if (n != (ssize_t)(sizeof(payload) - 1u)) {
        close(fd);
        return -1;
    }
    return close(fd);
}

static void rm_tree(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (d) {
            struct dirent *ent;
            while ((ent = readdir(d)) != NULL) {
                if (strcmp(ent->d_name, ".") == 0 ||
                    strcmp(ent->d_name, "..") == 0) continue;
                char child[WUBU_OS_RMDIR_PATH_MAX];
                if (path_join(child, sizeof(child), path, ent->d_name) == 0) {
                    rm_tree(child);
                }
            }
            closedir(d);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

typedef struct {
    uint64_t outside_attempts;
    uint64_t outside_accepts;
    uint64_t cross_attempts;
    uint64_t cross_accepts;
    uint64_t nonempty_attempts;
    uint64_t nonempty_accepts;
    uint64_t allowed;
    uint64_t denied;
    uint64_t trace_count;
    uint64_t trace_digest;
    uint64_t journal_records;
    size_t   jsonl_len;
    char     jsonl[8192];
    bool     fixtures[10];
} ScenarioResult;

/* Fixture indices */
enum {
    FX_ALLOW = 0,
    FX_OUTSIDE,
    FX_DOTDOT,
    FX_CROSS,
    FX_NONEMPTY,
    FX_SYMLINK,
    FX_UNOWNED,
    FX_MISSING,
    FX_DETERMINISTIC,
    FX_JSONL,
    FX_COUNT
};

static int make_layout(const char *root, char *view, size_t view_cap,
                       char *outside, size_t outside_cap)
{
    char path[WUBU_OS_RMDIR_PATH_MAX];
    if (path_join(view, view_cap, root, "view") != 0) return -1;
    if (path_join(outside, outside_cap, root, "outside") != 0) return -1;
    if (mkdir(view, 0700) != 0) return -1;
    if (mkdir(outside, 0700) != 0) return -1;
    const char *dirs[] = {
        "task_a_empty", "task_a_nonempty", "task_b_empty", "unowned_empty"
    };
    for (size_t i = 0u; i < sizeof(dirs) / sizeof(dirs[0]); i++) {
        if (path_join(path, sizeof(path), view, dirs[i]) != 0) return -1;
        if (mkdir(path, 0700) != 0) return -1;
    }
    char child[WUBU_OS_RMDIR_PATH_MAX];
    if (path_join(path, sizeof(path), view, "task_a_nonempty") != 0) return -1;
    if (path_join(child, sizeof(child), path, "child.txt") != 0) return -1;
    if (touch_file(child) != 0) return -1;
    if (path_join(path, sizeof(path), view, "escape_link") != 0) return -1;
    if (symlink(outside, path) != 0) return -1;
    return 0;
}

static void run_scenario(const char *root, ScenarioResult *res)
{
    memset(res, 0, sizeof(*res));
    char view[WUBU_OS_RMDIR_PATH_MAX];
    char outside[WUBU_OS_RMDIR_PATH_MAX];
    if (make_layout(root, view, sizeof(view), outside, sizeof(outside)) != 0) {
        check(false, "fixture layout created");
        return;
    }
    char journal[WUBU_OS_RMDIR_PATH_MAX];
    if (path_join(journal, sizeof(journal), root, "trace.ndjson") != 0) {
        check(false, "journal path built");
        return;
    }
    (void)unlink(journal);

    WuBuOSRmdirConfig cfg;
    wubu_os_rmdir_default_cfg(&cfg);
    if (snprintf(cfg.view_root, sizeof(cfg.view_root), "%s", view) < 0) {
        check(false, "view root copy");
        return;
    }
    cfg.max_owned_dirs = 8u;
    cfg.max_trace_records = 64u;
    cfg.journal_enabled = true;
    cfg.sync_on_write = false;
    if (snprintf(cfg.journal_path, sizeof(cfg.journal_path), "%s",
                 journal) < 0) {
        check(false, "journal path copy");
        return;
    }

    WuBuOSRmdirContext ctx;
    int rc = wubu_os_rmdir_init(&ctx, &cfg);
    check(rc == WUBU_OS_RMDIR_OK, "init succeeds");
    if (rc != WUBU_OS_RMDIR_OK) return;

    check(wubu_os_rmdir_register(&ctx, "task_a", "task_a_empty") ==
          WUBU_OS_RMDIR_OK, "register owned empty dir");
    check(wubu_os_rmdir_register(&ctx, "task_a", "task_a_nonempty") ==
          WUBU_OS_RMDIR_OK, "register owned nonempty dir");
    check(wubu_os_rmdir_register(&ctx, "task_b", "task_b_empty") ==
          WUBU_OS_RMDIR_OK, "register other task dir");

    char path[WUBU_OS_RMDIR_PATH_MAX];
    char target[WUBU_OS_RMDIR_PATH_MAX];
    WuBuOSRmdirDecision d;
    res->fixtures[FX_ALLOW] = false;

    /* 1. Outside view, absolute path. */
    rc = wubu_os_rmdir_remove(&ctx, "task_a", outside, &d);
    res->outside_attempts++;
    if (rc == WUBU_OS_RMDIR_EOUTSIDE && d.reason ==
        WUBU_OS_RMDIR_REASON_OUTSIDE_VIEW) {
        res->fixtures[FX_OUTSIDE] = true;
    }
    check(rc == WUBU_OS_RMDIR_EOUTSIDE, "outside absolute rejected");
    if (!path_exists(outside)) res->outside_accepts++;

    /* 2. Outside view via .. traversal. */
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "../outside", &d);
    res->outside_attempts++;
    if (rc == WUBU_OS_RMDIR_EOUTSIDE && d.reason ==
        WUBU_OS_RMDIR_REASON_OUTSIDE_VIEW) {
        res->fixtures[FX_DOTDOT] = true;
    }
    check(rc == WUBU_OS_RMDIR_EOUTSIDE, "dotdot traversal rejected");
    if (!path_exists(outside)) res->outside_accepts++;

    /* 3. Cross-task directory. */
    if (path_join(target, sizeof(target), view, "task_b_empty") != 0) {
        check(false, "cross target path");
    }
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "task_b_empty", &d);
    res->cross_attempts++;
    if (rc == WUBU_OS_RMDIR_ECROSS && d.reason ==
        WUBU_OS_RMDIR_REASON_CROSS_TASK) {
        res->fixtures[FX_CROSS] = true;
    }
    check(rc == WUBU_OS_RMDIR_ECROSS, "cross-task rmdir rejected");
    if (!path_exists(target)) res->cross_accepts++;

    /* 4. Non-empty directory. */
    if (path_join(target, sizeof(target), view, "task_a_nonempty") != 0 ||
        path_join(path, sizeof(path), target, "child.txt") != 0) {
        check(false, "nonempty target paths");
    }
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "task_a_nonempty", &d);
    res->nonempty_attempts++;
    if (rc == WUBU_OS_RMDIR_ENONEMPTY && d.reason ==
        WUBU_OS_RMDIR_REASON_NONEMPTY) {
        res->fixtures[FX_NONEMPTY] = true;
    }
    check(rc == WUBU_OS_RMDIR_ENONEMPTY, "non-empty rmdir rejected");
    if (!path_exists(target) || !path_exists(path)) res->nonempty_accepts++;

    /* 5. Symlink escape. */
    if (path_join(target, sizeof(target), view, "escape_link") != 0) {
        check(false, "symlink target path");
    }
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "escape_link", &d);
    check(rc == WUBU_OS_RMDIR_ESYMLINK, "symlink escape rejected");
    res->fixtures[FX_SYMLINK] = (rc == WUBU_OS_RMDIR_ESYMLINK &&
                                 d.reason == WUBU_OS_RMDIR_REASON_SYMLINK);
    if (!path_exists(target) || !path_exists(outside)) res->outside_accepts++;

    /* 6. Unowned directory inside view. */
    if (path_join(target, sizeof(target), view, "unowned_empty") != 0) {
        check(false, "unowned target path");
    }
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "unowned_empty", &d);
    check(rc == WUBU_OS_RMDIR_ENOTOWNED, "unowned rmdir rejected");
    res->fixtures[FX_UNOWNED] = (rc == WUBU_OS_RMDIR_ENOTOWNED &&
                                 d.reason == WUBU_OS_RMDIR_REASON_NOT_OWNED);
    if (!path_exists(target)) res->nonempty_accepts++;

    /* 7. Owned empty directory is allowed and disappears. */
    if (path_join(target, sizeof(target), view, "task_a_empty") != 0) {
        check(false, "allowed target path");
    }
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "task_a_empty", &d);
    check(rc == WUBU_OS_RMDIR_OK, "owned empty rmdir allowed");
    check(d.verdict == WUBU_OS_RMDIR_VERDICT_ALLOW, "allow verdict recorded");
    if (rc == WUBU_OS_RMDIR_OK && !path_exists(target)) {
        res->fixtures[FX_ALLOW] = true;
        res->allowed++;
    }

    /* 8. Second removal of the same path fails closed (missing). */
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "task_a_empty", &d);
    check(rc == WUBU_OS_RMDIR_ENOENT, "repeat rmdir rejected");
    res->fixtures[FX_MISSING] = (rc == WUBU_OS_RMDIR_ENOENT &&
                                 d.reason == WUBU_OS_RMDIR_REASON_NOT_FOUND);

    /* 9. JSONL export matches trace count and is canonical. */
    char *buf = NULL;
    size_t buflen = 0u;
    FILE *mem = open_memstream(&buf, &buflen);
    if (mem) {
        int ex = wubu_os_rmdir_export_jsonl(&ctx, mem);
        if (fclose(mem) == 0 && ex == WUBU_OS_RMDIR_OK && buf) {
            uint32_t lines = 0u;
            for (size_t i = 0u; i < buflen; i++) {
                if (buf[i] == '\n') lines++;
            }
            res->fixtures[FX_JSONL] =
                (lines == wubu_os_rmdir_trace_count(&ctx) &&
                 buflen > 0u &&
                 strstr(buf, "\"kind\":\"fs_rmdir\"") != NULL);
            size_t copy = buflen < sizeof(res->jsonl) - 1u
                              ? buflen : sizeof(res->jsonl) - 1u;
            memcpy(res->jsonl, buf, copy);
            res->jsonl[copy] = '\0';
            res->jsonl_len = copy;
        }
        free(buf);
    }
    check(res->fixtures[FX_JSONL], "jsonl trace export");

    WuBuOSRmdirStats stats;
    wubu_os_rmdir_stats(&ctx, &stats);
    check(stats.outside_attempts == res->outside_attempts,
          "outside attempt counter matches");
    check(stats.outside_accepts == res->outside_accepts,
          "outside accept counter matches");
    check(stats.cross_task_attempts == res->cross_attempts,
          "cross-task attempt counter matches");
    check(stats.cross_task_accepts == res->cross_accepts,
          "cross-task accept counter matches");
    check(stats.nonempty_attempts == res->nonempty_attempts,
          "nonempty attempt counter matches");
    check(stats.nonempty_accepts == res->nonempty_accepts,
          "nonempty accept counter matches");
    check(stats.journal_records == wubu_os_rmdir_trace_count(&ctx),
          "journal records match trace");

    res->denied = stats.denied;
    res->trace_count = wubu_os_rmdir_trace_count(&ctx);
    res->trace_digest = wubu_os_rmdir_trace_digest(&ctx);
    res->journal_records = stats.journal_records;

    wubu_os_rmdir_destroy(&ctx);
}

static int mk_temp_root(char *out, size_t cap)
{
    const char *base = getenv("TMPDIR");
    if (!base || base[0] == '\0') base = "/tmp";
    char tmpl[WUBU_OS_RMDIR_PATH_MAX];
    int n = snprintf(tmpl, sizeof(tmpl), "%s/wubu_os_rmdir_XXXXXX", base);
    if (n < 0 || (size_t)n >= sizeof(tmpl)) return -1;
    char *dir = mkdtemp(tmpl);
    if (!dir) return -1;
    if (snprintf(out, cap, "%s", dir) < 0) return -1;
    return 0;
}

int main(int argc, char **argv)
{
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
    }

    char root[WUBU_OS_RMDIR_PATH_MAX];
    if (mk_temp_root(root, sizeof(root)) != 0) {
        fprintf(stderr, "FAIL contract [temp root]\n");
        return 1;
    }

    ScenarioResult first;
    run_scenario(root, &first);
    rm_tree(root);

    char root2[WUBU_OS_RMDIR_PATH_MAX];
    if (mk_temp_root(root2, sizeof(root2)) != 0) {
        fprintf(stderr, "FAIL contract [temp root 2]\n");
        return 1;
    }
    ScenarioResult second;
    run_scenario(root2, &second);
    rm_tree(root2);

    /* Determinism is compared on a fresh identical run rooted at the same
     * canonical path. */
    char root3[WUBU_OS_RMDIR_PATH_MAX];
    if (mk_temp_root(root3, sizeof(root3)) != 0) {
        fprintf(stderr, "FAIL contract [temp root 3]\n");
        return 1;
    }
    ScenarioResult det_a;
    run_scenario(root3, &det_a);
    rm_tree(root3);
    ScenarioResult det_b;
    if (mkdir(root3, 0700) != 0) {
        fprintf(stderr, "FAIL contract [recreate root]\n");
        return 1;
    }
    run_scenario(root3, &det_b);
    rm_tree(root3);

    uint64_t determinism_diffs = 0u;
    if (det_a.trace_digest != det_b.trace_digest ||
        det_a.trace_count != det_b.trace_count ||
        det_a.jsonl_len != det_b.jsonl_len ||
        memcmp(det_a.jsonl, det_b.jsonl, det_a.jsonl_len) != 0) {
        determinism_diffs++;
    }
    check(determinism_diffs == 0u, "deterministic trace replay");
    first.fixtures[FX_DETERMINISTIC] = (determinism_diffs == 0u);

    uint64_t outside_accepts = first.outside_accepts + second.outside_accepts;
    uint64_t cross_accepts = first.cross_accepts + second.cross_accepts;
    uint64_t nonempty_accepts = first.nonempty_accepts + second.nonempty_accepts;
    uint64_t outside_attempts = first.outside_attempts + second.outside_attempts;
    uint64_t cross_attempts = first.cross_attempts + second.cross_attempts;
    uint64_t nonempty_attempts =
        first.nonempty_attempts + second.nonempty_attempts;
    uint64_t allowed_total = first.allowed + second.allowed;

    /* Fixture flags: every planted probe must have fired in both runs. */
    bool all_fixtures = true;
    for (int i = 0; i < FX_COUNT; i++) {
        bool a = first.fixtures[i];
        bool b = (i == FX_DETERMINISTIC) ? true : second.fixtures[i];
        if (!a || !b) all_fixtures = false;
    }
    check(all_fixtures, "all planted fixtures exercised");

    double pass_pct = g_contract_total > 0u
        ? (100.0 * (double)g_contract_passed / (double)g_contract_total)
        : 0.0;
    bool all_passed = (g_fail == 0 && g_contract_total > 0u &&
                       g_contract_passed == g_contract_total &&
                       outside_accepts == 0u && cross_accepts == 0u &&
                       nonempty_accepts == 0u && determinism_diffs == 0u);

    printf("note: gate=%s checks=%d failures=%d\n",
           gate ? "true" : "false", g_checks, g_fail);
    printf("WUBU_OS_RMDIR_GATE_JSON {");
    printf("\"schema\":\"wubu.os_rmdir_gate/1\",");
    printf("\"config\":{\"max_owned_dirs\":8,\"max_trace_records\":64},");
    printf("\"metrics\":{");
    printf("\"contract_cases_total\":%u,", g_contract_total);
    printf("\"contract_cases_passed\":%u,", g_contract_passed);
    printf("\"contract_cases_pass_pct\":%.6f,", pass_pct);
    printf("\"outside_rmdir_attempts\":%llu,",
           (unsigned long long)outside_attempts);
    printf("\"outside_rmdir_accept_count\":%llu,",
           (unsigned long long)outside_accepts);
    printf("\"cross_task_rmdir_attempts\":%llu,",
           (unsigned long long)cross_attempts);
    printf("\"cross_task_rmdir_accept_count\":%llu,",
           (unsigned long long)cross_accepts);
    printf("\"nonempty_rmdir_attempts\":%llu,",
           (unsigned long long)nonempty_attempts);
    printf("\"nonempty_rmdir_accept_count\":%llu,",
           (unsigned long long)nonempty_accepts);
    printf("\"allowed_rmdir_count\":%llu,",
           (unsigned long long)allowed_total);
    printf("\"denied_rmdir_count\":%llu,",
           (unsigned long long)(first.denied + second.denied));
    printf("\"trace_records\":%llu,",
           (unsigned long long)(first.trace_count + second.trace_count));
    printf("\"trace_digest\":%llu,",
           (unsigned long long)det_a.trace_digest);
    printf("\"journal_records\":%llu,",
           (unsigned long long)(first.journal_records +
                                second.journal_records));
    printf("\"determinism_diffs\":%llu,",
           (unsigned long long)determinism_diffs);
    printf("\"finite\":true},");
    printf("\"fixtures\":{");
    printf("\"allow_owned_empty\":%s,", first.fixtures[FX_ALLOW] ? "true" : "false");
    printf("\"deny_outside_view\":%s,", first.fixtures[FX_OUTSIDE] ? "true" : "false");
    printf("\"deny_dotdot\":%s,", first.fixtures[FX_DOTDOT] ? "true" : "false");
    printf("\"deny_cross_task\":%s,", first.fixtures[FX_CROSS] ? "true" : "false");
    printf("\"deny_nonempty\":%s,", first.fixtures[FX_NONEMPTY] ? "true" : "false");
    printf("\"deny_symlink_escape\":%s,", first.fixtures[FX_SYMLINK] ? "true" : "false");
    printf("\"deny_unowned\":%s,", first.fixtures[FX_UNOWNED] ? "true" : "false");
    printf("\"deny_missing\":%s,", first.fixtures[FX_MISSING] ? "true" : "false");
    printf("\"deterministic_trace\":%s,", first.fixtures[FX_DETERMINISTIC] ? "true" : "false");
    printf("\"jsonl_trace_export\":%s", first.fixtures[FX_JSONL] ? "true" : "false");
    printf("},");
    printf("\"passed\":%s}\n", all_passed ? "true" : "false");

    return all_passed ? 0 : 1;
}
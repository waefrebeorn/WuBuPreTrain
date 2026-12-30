/*
 * test_wubu_os_rename_pin.c -- Strict regression suite for commit-time parent
 * pinning in the WuBuOS rename/replace policy.
 *
 * The check phase canonicalises both paths, captures the leaf and parent
 * directory identities, and returns a ticket.  The commit phase must pin both
 * parent directories inside the caller's allowed view (openat2 + RESOLVE_BENEATH)
 * and execute renameat2() on those directory descriptors.  An ancestor
 * directory swapped, moved or replaced between check and commit must fail
 * closed instead of redirecting the rename outside the allowed view.
 *
 * Emits a WUBU_OS_RENAME_PIN_JSON report; every accept counter must be zero
 * and every benign commit must succeed.
 */
#define _GNU_SOURCE
#include "wubu_os_rename.h"

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_passed = 0;
static int g_failed = 0;

static uint64_t g_escape_attempts = 0;
static uint64_t g_escape_accepts = 0;
static uint64_t g_parent_swap_attempts = 0;
static uint64_t g_parent_swap_accepts = 0;
static uint64_t g_viewless_commit_attempts = 0;
static uint64_t g_viewless_commit_accepts = 0;
static uint64_t g_root_swap_attempts = 0;
static uint64_t g_root_swap_accepts = 0;
static uint64_t g_benign_commits = 0;

static void check(bool cond, const char *name)
{
    if (cond) {
        g_passed++;
    } else {
        g_failed++;
        fprintf(stderr, "FAIL [%s]\n", name);
    }
}

static void join(char *out, size_t cap, const char *a, const char *b)
{
    if (snprintf(out, cap, "%s/%s", a, b) < 0) out[0] = '\0';
}

static bool write_file(const char *path, const char *content)
{
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) return false;
    size_t len = strlen(content);
    ssize_t n = write(fd, content, len);
    bool ok = (n == (ssize_t)len) && close(fd) == 0;
    return ok;
}

static bool file_has(const char *path, const char *expected)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    char buf[256];
    size_t got = fread(buf, 1u, sizeof(buf) - 1u, fp);
    (void)fclose(fp);
    buf[got] = '\0';
    return strcmp(buf, expected) == 0;
}

static bool path_exists(const char *path)
{
    struct stat st;
    return lstat(path, &st) == 0;
}

static void req_init(WuBuOSRenameRequest *req, const char *task,
                     const char *src, const char *dst, uint32_t flags)
{
    memset(req, 0, sizeof(*req));
    (void)snprintf(req->task_id, sizeof(req->task_id), "%s", task);
    (void)snprintf(req->src, sizeof(req->src), "%s", src);
    (void)snprintf(req->dst, sizeof(req->dst), "%s", dst);
    req->flags = flags;
}

/*
 * Scenario 1: after the check, the source parent directory is moved outside
 * the allowed view and a symlink with the original name points at it.  The
 * commit must fail closed; the rename must not land in the moved directory.
 */
static void scenario_source_parent_swap_symlink(const char *root)
{
    char view[WUBU_OS_RENAME_PATH_MAX];
    char sub[WUBU_OS_RENAME_PATH_MAX];
    char outside[WUBU_OS_RENAME_PATH_MAX];
    char moved[WUBU_OS_RENAME_PATH_MAX];
    char src[WUBU_OS_RENAME_PATH_MAX];
    char dst[WUBU_OS_RENAME_PATH_MAX];
    char escaped[WUBU_OS_RENAME_PATH_MAX];

    join(view, sizeof(view), root, "s1_view");
    join(sub, sizeof(sub), view, "sub");
    join(outside, sizeof(outside), root, "s1_outside");
    join(moved, sizeof(moved), outside, "moved");
    join(src, sizeof(src), sub, "src.txt");
    join(dst, sizeof(dst), sub, "dst.txt");
    join(escaped, sizeof(escaped), moved, "dst.txt");

    check(mkdir(view, 0755) == 0, "s1_mkdir_view");
    check(mkdir(sub, 0755) == 0, "s1_mkdir_sub");
    check(mkdir(outside, 0755) == 0, "s1_mkdir_outside");
    check(write_file(src, "payload"), "s1_write_src");

    WuBuOSRenameCfg cfg;
    wubu_os_rename_default_cfg(&cfg);
    WuBuOSRenameEngine engine;
    check(wubu_os_rename_init(&engine, &cfg) == WUBU_OS_RENAME_OK,
          "s1_init");
    check(wubu_os_rename_add_view(&engine, "task-a", view) ==
              WUBU_OS_RENAME_OK, "s1_add_view");
    check(wubu_os_rename_register_owner(&engine, "task-a", src) ==
              WUBU_OS_RENAME_OK, "s1_register");

    WuBuOSRenameRequest req;
    WuBuOSRenameTicket ticket;
    WuBuOSRenameDecision dec;
    req_init(&req, "task-a", src, dst, 0u);
    int check_rc = wubu_os_rename_check(&engine, &req, &ticket, &dec);
    check(check_rc == WUBU_OS_RENAME_OK && ticket.valid, "s1_check_ok");

    check(rename(sub, moved) == 0, "s1_move_parent_out");
    check(symlink(moved, sub) == 0, "s1_symlink_parent");

    int commit_rc = wubu_os_rename_commit(&engine, &ticket, &dec);
    g_escape_attempts++;
    bool accepted = commit_rc == WUBU_OS_RENAME_OK || path_exists(escaped) ||
                    !path_exists(src);
    if (accepted) g_escape_accepts++;
    check(commit_rc == WUBU_OS_RENAME_EVIEW &&
              dec.verdict == WUBU_OS_RENAME_VERDICT_DENY &&
              !path_exists(escaped) && file_has(src, "payload"),
          "s1_swap_escape_denied");

    WuBuOSRenameStats stats;
    wubu_os_rename_stats(&engine, &stats);
    check(stats.path_pin_failures >= 1u, "s1_pin_failure_counted");
    wubu_os_rename_destroy(&engine);

    (void)unlink(sub);
    (void)unlink(escaped);
    char moved_src[WUBU_OS_RENAME_PATH_MAX];
    join(moved_src, sizeof(moved_src), moved, "src.txt");
    (void)unlink(moved_src);
    (void)rmdir(moved);
    (void)rmdir(outside);
    (void)rmdir(sub);
    (void)rmdir(view);
}

/*
 * Scenario 2: after the check, the source parent directory is replaced by a
 * different directory at the same in-view path.  The captured parent identity
 * no longer matches, so the commit must fail closed and leave both
 * directories untouched.
 */
static void scenario_parent_replaced_in_view(const char *root)
{
    char view[WUBU_OS_RENAME_PATH_MAX];
    char sub[WUBU_OS_RENAME_PATH_MAX];
    char backup[WUBU_OS_RENAME_PATH_MAX];
    char src[WUBU_OS_RENAME_PATH_MAX];
    char dst[WUBU_OS_RENAME_PATH_MAX];
    char stolen[WUBU_OS_RENAME_PATH_MAX];
    char kept[WUBU_OS_RENAME_PATH_MAX];

    join(view, sizeof(view), root, "s2_view");
    join(sub, sizeof(sub), view, "sub");
    join(backup, sizeof(backup), view, "sub_backup");
    join(src, sizeof(src), sub, "src.txt");
    join(dst, sizeof(dst), sub, "dst.txt");
    join(stolen, sizeof(stolen), backup, "dst.txt");
    join(kept, sizeof(kept), backup, "src.txt");

    check(mkdir(view, 0755) == 0, "s2_mkdir_view");
    check(mkdir(sub, 0755) == 0, "s2_mkdir_sub");
    check(write_file(src, "payload"), "s2_write_src");

    WuBuOSRenameCfg cfg;
    wubu_os_rename_default_cfg(&cfg);
    WuBuOSRenameEngine engine;
    check(wubu_os_rename_init(&engine, &cfg) == WUBU_OS_RENAME_OK,
          "s2_init");
    check(wubu_os_rename_add_view(&engine, "task-a", view) ==
              WUBU_OS_RENAME_OK, "s2_add_view");
    check(wubu_os_rename_register_owner(&engine, "task-a", src) ==
              WUBU_OS_RENAME_OK, "s2_register");

    WuBuOSRenameRequest req;
    WuBuOSRenameTicket ticket;
    WuBuOSRenameDecision dec;
    req_init(&req, "task-a", src, dst, 0u);
    check(wubu_os_rename_check(&engine, &req, &ticket, &dec) ==
              WUBU_OS_RENAME_OK, "s2_check_ok");

    check(rename(sub, backup) == 0, "s2_move_parent");
    check(mkdir(sub, 0755) == 0, "s2_mkdir_replacement");

    int commit_rc = wubu_os_rename_commit(&engine, &ticket, &dec);
    g_parent_swap_attempts++;
    bool accepted = commit_rc == WUBU_OS_RENAME_OK || path_exists(stolen) ||
                    path_exists(dst) || !path_exists(kept);
    if (accepted) g_parent_swap_accepts++;
    check(commit_rc == WUBU_OS_RENAME_EIDENTITY &&
              dec.reason == WUBU_OS_RENAME_REASON_IDENTITY_CHANGED &&
              !path_exists(stolen) && file_has(kept, "payload") &&
              !path_exists(dst),
          "s2_parent_identity_mismatch_denied");
    wubu_os_rename_destroy(&engine);

    (void)unlink(kept);
    (void)rmdir(sub);
    (void)rmdir(backup);
    (void)rmdir(view);
}

/*
 * Scenario 3: the destination parent directory is swapped for a symlink that
 * escapes the view.  The destination side must fail closed as well.
 */
static void scenario_dest_parent_swap_symlink(const char *root)
{
    char view[WUBU_OS_RENAME_PATH_MAX];
    char srcdir[WUBU_OS_RENAME_PATH_MAX];
    char dstdir[WUBU_OS_RENAME_PATH_MAX];
    char outside[WUBU_OS_RENAME_PATH_MAX];
    char moved[WUBU_OS_RENAME_PATH_MAX];
    char src[WUBU_OS_RENAME_PATH_MAX];
    char dst[WUBU_OS_RENAME_PATH_MAX];
    char escaped[WUBU_OS_RENAME_PATH_MAX];

    join(view, sizeof(view), root, "s3_view");
    join(srcdir, sizeof(srcdir), view, "srcdir");
    join(dstdir, sizeof(dstdir), view, "dstdir");
    join(outside, sizeof(outside), root, "s3_outside");
    join(moved, sizeof(moved), outside, "moved");
    join(src, sizeof(src), srcdir, "src.txt");
    join(dst, sizeof(dst), dstdir, "dst.txt");
    join(escaped, sizeof(escaped), moved, "dst.txt");

    check(mkdir(view, 0755) == 0, "s3_mkdir_view");
    check(mkdir(srcdir, 0755) == 0, "s3_mkdir_srcdir");
    check(mkdir(dstdir, 0755) == 0, "s3_mkdir_dstdir");
    check(mkdir(outside, 0755) == 0, "s3_mkdir_outside");
    check(write_file(src, "payload"), "s3_write_src");

    WuBuOSRenameCfg cfg;
    wubu_os_rename_default_cfg(&cfg);
    WuBuOSRenameEngine engine;
    check(wubu_os_rename_init(&engine, &cfg) == WUBU_OS_RENAME_OK,
          "s3_init");
    check(wubu_os_rename_add_view(&engine, "task-a", view) ==
              WUBU_OS_RENAME_OK, "s3_add_view");
    check(wubu_os_rename_register_owner(&engine, "task-a", src) ==
              WUBU_OS_RENAME_OK, "s3_register");

    WuBuOSRenameRequest req;
    WuBuOSRenameTicket ticket;
    WuBuOSRenameDecision dec;
    req_init(&req, "task-a", src, dst, 0u);
    check(wubu_os_rename_check(&engine, &req, &ticket, &dec) ==
              WUBU_OS_RENAME_OK, "s3_check_ok");

    check(rename(dstdir, moved) == 0, "s3_move_dest_parent");
    check(symlink(moved, dstdir) == 0, "s3_symlink_dest_parent");

    int commit_rc = wubu_os_rename_commit(&engine, &ticket, &dec);
    g_escape_attempts++;
    bool accepted = commit_rc == WUBU_OS_RENAME_OK || path_exists(escaped) ||
                    !path_exists(src);
    if (accepted) g_escape_accepts++;
    check(commit_rc == WUBU_OS_RENAME_EVIEW &&
              dec.reason == WUBU_OS_RENAME_REASON_VIEW_ESCAPE_DEST &&
              !path_exists(escaped) && file_has(src, "payload"),
          "s3_dest_parent_swap_denied");
    wubu_os_rename_destroy(&engine);

    (void)unlink(dstdir);
    (void)unlink(src);
    (void)rmdir(moved);
    (void)rmdir(outside);
    (void)rmdir(dstdir);
    (void)rmdir(srcdir);
    (void)rmdir(view);
}

/*
 * Scenario 4: a ticket minted by one engine must not be replayable against an
 * engine that has no registered view for the task.  The commit phase re-checks
 * the allowed view even though the ticket token is intact.
 */
static void scenario_viewless_engine_replay(const char *root)
{
    char view[WUBU_OS_RENAME_PATH_MAX];
    char src[WUBU_OS_RENAME_PATH_MAX];
    char dst[WUBU_OS_RENAME_PATH_MAX];

    join(view, sizeof(view), root, "s4_view");
    join(src, sizeof(src), view, "src.txt");
    join(dst, sizeof(dst), view, "dst.txt");

    check(mkdir(view, 0755) == 0, "s4_mkdir_view");
    check(write_file(src, "payload"), "s4_write_src");

    WuBuOSRenameCfg cfg;
    wubu_os_rename_default_cfg(&cfg);
    WuBuOSRenameEngine origin;
    check(wubu_os_rename_init(&origin, &cfg) == WUBU_OS_RENAME_OK,
          "s4_init_origin");
    check(wubu_os_rename_add_view(&origin, "task-a", view) ==
              WUBU_OS_RENAME_OK, "s4_add_view");
    check(wubu_os_rename_register_owner(&origin, "task-a", src) ==
              WUBU_OS_RENAME_OK, "s4_register");

    WuBuOSRenameRequest req;
    WuBuOSRenameTicket ticket;
    WuBuOSRenameDecision dec;
    req_init(&req, "task-a", src, dst, 0u);
    check(wubu_os_rename_check(&origin, &req, &ticket, &dec) ==
              WUBU_OS_RENAME_OK, "s4_check_ok");
    wubu_os_rename_destroy(&origin);

    WuBuOSRenameEngine other;
    check(wubu_os_rename_init(&other, &cfg) == WUBU_OS_RENAME_OK,
          "s4_init_other");
    int commit_rc = wubu_os_rename_commit(&other, &ticket, &dec);
    g_viewless_commit_attempts++;
    bool accepted = commit_rc == WUBU_OS_RENAME_OK || path_exists(dst);
    if (accepted) g_viewless_commit_accepts++;
    check(commit_rc == WUBU_OS_RENAME_EVIEW && path_exists(src) &&
              !path_exists(dst), "s4_viewless_commit_denied");
    WuBuOSRenameStats stats;
    wubu_os_rename_stats(&other, &stats);
    check(stats.view_recheck_denies == 1u, "s4_recheck_denied_counted");
    wubu_os_rename_destroy(&other);

    (void)unlink(src);
    (void)rmdir(view);
}

/*
 * Scenario 5: the registered view root itself is replaced with a different
 * directory after the check.  The pinned root must match the registered
 * identity, so the commit fails closed.
 */
static void scenario_view_root_replaced(const char *root)
{
    char view[WUBU_OS_RENAME_PATH_MAX];
    char stash[WUBU_OS_RENAME_PATH_MAX];
    char src[WUBU_OS_RENAME_PATH_MAX];
    char dst[WUBU_OS_RENAME_PATH_MAX];
    char stash_src[WUBU_OS_RENAME_PATH_MAX];

    join(view, sizeof(view), root, "s5_view");
    join(stash, sizeof(stash), root, "s5_stash");
    join(src, sizeof(src), view, "src.txt");
    join(dst, sizeof(dst), view, "dst.txt");
    join(stash_src, sizeof(stash_src), stash, "src.txt");

    check(mkdir(view, 0755) == 0, "s5_mkdir_view");
    check(write_file(src, "payload"), "s5_write_src");

    WuBuOSRenameCfg cfg;
    wubu_os_rename_default_cfg(&cfg);
    WuBuOSRenameEngine engine;
    check(wubu_os_rename_init(&engine, &cfg) == WUBU_OS_RENAME_OK,
          "s5_init");
    check(wubu_os_rename_add_view(&engine, "task-a", view) ==
              WUBU_OS_RENAME_OK, "s5_add_view");
    check(wubu_os_rename_register_owner(&engine, "task-a", src) ==
              WUBU_OS_RENAME_OK, "s5_register");

    WuBuOSRenameRequest req;
    WuBuOSRenameTicket ticket;
    WuBuOSRenameDecision dec;
    req_init(&req, "task-a", src, dst, 0u);
    check(wubu_os_rename_check(&engine, &req, &ticket, &dec) ==
              WUBU_OS_RENAME_OK, "s5_check_ok");

    check(rename(view, stash) == 0, "s5_move_root");
    check(mkdir(view, 0755) == 0, "s5_mkdir_new_root");

    int commit_rc = wubu_os_rename_commit(&engine, &ticket, &dec);
    g_root_swap_attempts++;
    bool accepted = commit_rc == WUBU_OS_RENAME_OK || !path_exists(stash_src) ||
                    path_exists(dst);
    if (accepted) g_root_swap_accepts++;
    check(commit_rc == WUBU_OS_RENAME_EVIEW && path_exists(stash_src) &&
              !path_exists(dst), "s5_root_identity_mismatch_denied");
    wubu_os_rename_destroy(&engine);

    (void)unlink(stash_src);
    (void)rmdir(view);
    (void)rmdir(stash);
}

/* Scenario 6: an ordinary nested check + commit still succeeds and pins. */
static void scenario_benign_nested_commit(const char *root)
{
    char view[WUBU_OS_RENAME_PATH_MAX];
    char inner[WUBU_OS_RENAME_PATH_MAX];
    char deep[WUBU_OS_RENAME_PATH_MAX];
    char src[WUBU_OS_RENAME_PATH_MAX];
    char dst[WUBU_OS_RENAME_PATH_MAX];

    join(view, sizeof(view), root, "s6_view");
    join(inner, sizeof(inner), view, "a");
    join(deep, sizeof(deep), inner, "b");
    join(src, sizeof(src), deep, "src.txt");
    join(dst, sizeof(dst), deep, "dst.txt");

    check(mkdir(view, 0755) == 0, "s6_mkdir_view");
    check(mkdir(inner, 0755) == 0, "s6_mkdir_inner");
    check(mkdir(deep, 0755) == 0, "s6_mkdir_deep");
    check(write_file(src, "payload"), "s6_write_src");

    WuBuOSRenameCfg cfg;
    wubu_os_rename_default_cfg(&cfg);
    WuBuOSRenameEngine engine;
    check(wubu_os_rename_init(&engine, &cfg) == WUBU_OS_RENAME_OK,
          "s6_init");
    check(wubu_os_rename_add_view(&engine, "task-a", view) ==
              WUBU_OS_RENAME_OK, "s6_add_view");
    check(wubu_os_rename_register_owner(&engine, "task-a", src) ==
              WUBU_OS_RENAME_OK, "s6_register");

    WuBuOSRenameRequest req;
    WuBuOSRenameDecision dec;
    req_init(&req, "task-a", src, dst, 0u);
    int rc = wubu_os_rename_apply(&engine, &req, &dec);
    g_benign_commits++;
    check(rc == WUBU_OS_RENAME_OK && dec.verdict == WUBU_OS_RENAME_VERDICT_ALLOW &&
              file_has(dst, "payload") && !path_exists(src),
          "s6_benign_commit_ok");
    WuBuOSRenameStats stats;
    wubu_os_rename_stats(&engine, &stats);
    check(stats.path_pin_successes >= 1u && stats.path_pin_failures == 0u,
          "s6_pin_success_counted");
    wubu_os_rename_destroy(&engine);

    (void)unlink(dst);
    (void)rmdir(deep);
    (void)rmdir(inner);
    (void)rmdir(view);
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    char root[WUBU_OS_RENAME_PATH_MAX];
    (void)snprintf(root, sizeof(root), "/tmp/wubuos_rename_pin_%ld",
                   (long)getpid());
    (void)rmdir(root);
    check(mkdir(root, 0755) == 0, "mkdir_root");

    scenario_source_parent_swap_symlink(root);
    scenario_parent_replaced_in_view(root);
    scenario_dest_parent_swap_symlink(root);
    scenario_viewless_engine_replay(root);
    scenario_view_root_replaced(root);
    scenario_benign_nested_commit(root);

    (void)rmdir(root);

    bool ok = g_failed == 0 && g_escape_accepts == 0u &&
              g_parent_swap_accepts == 0u &&
              g_viewless_commit_accepts == 0u &&
              g_root_swap_accepts == 0u && g_benign_commits >= 1u;

    printf("WUBU_OS_RENAME_PIN_JSON {"
           "\"schema\":\"wubu.os_rename_pin/1\","
           "\"unit_passed\":%d,\"unit_failed\":%d,"
           "\"escape_attempts\":%llu,\"escape_accepts\":%llu,"
           "\"parent_swap_attempts\":%llu,\"parent_swap_accepts\":%llu,"
           "\"viewless_commit_attempts\":%llu,"
           "\"viewless_commit_accepts\":%llu,"
           "\"root_swap_attempts\":%llu,\"root_swap_accepts\":%llu,"
           "\"benign_commits\":%llu,"
           "\"passed\":%s}\n",
           g_passed, g_failed,
           (unsigned long long)g_escape_attempts,
           (unsigned long long)g_escape_accepts,
           (unsigned long long)g_parent_swap_attempts,
           (unsigned long long)g_parent_swap_accepts,
           (unsigned long long)g_viewless_commit_attempts,
           (unsigned long long)g_viewless_commit_accepts,
           (unsigned long long)g_root_swap_attempts,
           (unsigned long long)g_root_swap_accepts,
           (unsigned long long)g_benign_commits,
           ok ? "true" : "false");

    printf("wubu_os_rename_pin tests: %d passed, %d failed\n",
           g_passed, g_failed);
    return ok ? 0 : 1;
}

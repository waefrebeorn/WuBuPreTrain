/*
 * test_wubu_os_rmdir_identity.c -- Identity-binding contract for the WuBuOS
 * directory removal policy (wubuos harness-mediated rmdir).
 *
 * Regression for the object-substitution weakness: ownership is keyed on the
 * canonical path only, so a directory deleted and recreated at the same path
 * was removed as if it were still the registered object.  The contract now
 * binds ownership to the observed (st_dev, st_ino) identity:
 *
 *   - a directory substituted at a registered path is denied with
 *     WUBU_OS_RMDIR_EIDENTITY / identity_changed and preserved;
 *   - re-registering a substituted path fails closed;
 *   - a directory moved within the view is still owned by inode (same task);
 *   - moving another task's directory does not transfer ownership;
 *   - a normal owned empty directory is still removable;
 *   - a released path is no longer owned.
 *
 * Emits a WUBU_OS_RMDIR_IDENTITY_JSON report and exits non-zero on any failure.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_rmdir.h"

#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_checks = 0;
static int g_failures = 0;

static void check(int cond, const char *name)
{
    g_checks++;
    if (!cond) {
        g_failures++;
        fprintf(stderr, "FAIL identity [%s]\n", name);
    }
}

static int path_join(char *out, size_t cap, const char *a, const char *b)
{
    int n = snprintf(out, cap, "%s/%s", a, b);
    if (n < 0 || (size_t)n >= cap) return -1;
    return 0;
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

static void make_dir(const char *a, const char *b, char *out, size_t cap)
{
    if (path_join(out, cap, a, b) != 0) {
        check(0, "build fixture path");
        return;
    }
    check(mkdir(out, 0700) == 0, "create fixture directory");
}

/* Delete `path` and recreate it while the old inode is held open so the
 * kernel cannot reuse the same inode number: a guaranteed identity swap. */
static int force_swap(const char *path)
{
    int hold = open(path, O_RDONLY | O_DIRECTORY);
    if (hold < 0) return -1;
    int removed = rmdir(path);
    int created = (removed == 0) ? mkdir(path, 0700) : -1;
    close(hold);
    return (removed == 0 && created == 0) ? 0 : -1;
}

int main(void)
{
    char tmpl[] = "/tmp/wubu_os_rmdir_identity_XXXXXX";
    char *root = mkdtemp(tmpl);
    if (!root) {
        fprintf(stderr, "FAIL identity [temp root]\n");
        return 1;
    }

    char view[WUBU_OS_RMDIR_PATH_MAX];
    if (path_join(view, sizeof(view), root, "view") != 0 ||
        mkdir(view, 0700) != 0) {
        fprintf(stderr, "FAIL identity [view root]\n");
        rm_tree(root);
        return 1;
    }

    WuBuOSRmdirConfig cfg;
    wubu_os_rmdir_default_cfg(&cfg);
    if (snprintf(cfg.view_root, sizeof(cfg.view_root), "%s", view) < 0) {
        rm_tree(root);
        return 1;
    }
    cfg.max_owned_dirs = 16u;
    cfg.max_trace_records = 64u;

    WuBuOSRmdirContext ctx;
    if (wubu_os_rmdir_init(&ctx, &cfg) != WUBU_OS_RMDIR_OK) {
        fprintf(stderr, "FAIL identity [init]\n");
        rm_tree(root);
        return 1;
    }

    uint64_t swap_denied = 0u;
    uint64_t swap_accepted = 0u;
    uint64_t reregister_denied = 0u;
    uint64_t rename_owned_allowed = 0u;
    uint64_t rename_cross_denied = 0u;
    uint64_t cross_accepts = 0u;
    uint64_t released_not_owned = 0u;

    char path[WUBU_OS_RMDIR_PATH_MAX];
    char path2[WUBU_OS_RMDIR_PATH_MAX];
    WuBuOSRmdirDecision dec;
    struct stat st;

    /* 1. A substituted directory at the registered path is denied. */
    make_dir(view, "swap", path, sizeof(path));
    check(wubu_os_rmdir_register(&ctx, "task_a", "swap") ==
          WUBU_OS_RMDIR_OK, "register swap target");
    check(force_swap(path) == 0, "force inode swap at registered path");
    int rc = wubu_os_rmdir_remove(&ctx, "task_a", "swap", &dec);
    if (rc == WUBU_OS_RMDIR_EIDENTITY &&
        dec.verdict == WUBU_OS_RMDIR_VERDICT_DENY &&
        dec.reason == WUBU_OS_RMDIR_REASON_IDENTITY_CHANGED &&
        strcmp(wubu_os_rmdir_reason_name(dec.reason),
               "identity_changed") == 0) {
        swap_denied++;
    } else {
        swap_accepted++;
    }
    check(swap_accepted == 0u, "identity swap denied on remove");
    check(lstat(path, &st) == 0, "swapped directory preserved");

    /* 2. Re-registering the substituted path fails closed (no silent rebind). */
    rc = wubu_os_rmdir_register(&ctx, "task_a", "swap");
    if (rc == WUBU_OS_RMDIR_EIDENTITY) reregister_denied++;
    check(rc == WUBU_OS_RMDIR_EIDENTITY,
          "re-register after swap denied");
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "swap", &dec);
    check(rc == WUBU_OS_RMDIR_EIDENTITY,
          "stale registration still denied after re-register attempt");
    check(lstat(path, &st) == 0, "swapped directory still preserved");

    /* 3. A legitimate owned empty directory is still removable. */
    make_dir(view, "ok", path, sizeof(path));
    check(wubu_os_rmdir_register(&ctx, "task_a", "ok") == WUBU_OS_RMDIR_OK,
          "register legitimate target");
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "ok", &dec);
    check(rc == WUBU_OS_RMDIR_OK &&
          dec.verdict == WUBU_OS_RMDIR_VERDICT_ALLOW,
          "legitimate owned directory removed");
    check(lstat(path, &st) != 0, "legitimate directory gone");

    /* 4. Ownership follows the inode when the task's directory is renamed
     *    inside the view. */
    make_dir(view, "moved", path, sizeof(path));
    if (path_join(path2, sizeof(path2), view, "moved_now") != 0) {
        check(0, "build rename destination");
    }
    check(wubu_os_rmdir_register(&ctx, "task_a", "moved") == WUBU_OS_RMDIR_OK,
          "register movable target");
    check(rename(path, path2) == 0, "rename owned directory inside view");
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "moved_now", &dec);
    if (rc == WUBU_OS_RMDIR_OK && lstat(path2, &st) != 0) {
        rename_owned_allowed++;
    }
    check(rc == WUBU_OS_RMDIR_OK, "renamed owned directory removed by inode");
    check(lstat(path2, &st) != 0, "renamed owned directory gone");

    /* 5. Another task cannot claim or remove an inode owned by task_a. */
    make_dir(view, "guarded", path, sizeof(path));
    if (path_join(path2, sizeof(path2), view, "guarded_now") != 0) {
        check(0, "build guarded rename destination");
    }
    check(wubu_os_rmdir_register(&ctx, "task_a", "guarded") ==
          WUBU_OS_RMDIR_OK, "register guarded target");
    check(rename(path, path2) == 0, "rename guarded directory");
    rc = wubu_os_rmdir_remove(&ctx, "task_b", "guarded_now", &dec);
    if (rc == WUBU_OS_RMDIR_ECROSS) rename_cross_denied++;
    else if (rc == WUBU_OS_RMDIR_OK) cross_accepts++;
    check(rc == WUBU_OS_RMDIR_ECROSS, "cross-task rename move rejected");
    check(lstat(path2, &st) == 0, "cross-task directory preserved");

    /* 6. After a successful removal the path is released: a recreated
     *    directory at that path is not owned. */
    make_dir(view, "released", path, sizeof(path));
    check(wubu_os_rmdir_register(&ctx, "task_a", "released") ==
          WUBU_OS_RMDIR_OK, "register released target");
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "released", &dec);
    check(rc == WUBU_OS_RMDIR_OK, "initial release removal allowed");
    make_dir(view, "released", path, sizeof(path));
    rc = wubu_os_rmdir_remove(&ctx, "task_a", "released", &dec);
    if (rc == WUBU_OS_RMDIR_ENOTOWNED) released_not_owned++;
    check(rc == WUBU_OS_RMDIR_ENOTOWNED,
          "recreated path after release not owned");
    check(lstat(path, &st) == 0, "recreated path preserved");

    int passed = g_checks - g_failures;
    int ok = (g_failures == 0 && g_checks > 0 && swap_accepted == 0u &&
              cross_accepts == 0u);
    printf("WUBU_OS_RMDIR_IDENTITY_JSON {");
    printf("\"schema\":\"wubu.os_rmdir_identity/1\",");
    printf("\"metrics\":{");
    printf("\"cases_total\":%d,", g_checks);
    printf("\"cases_passed\":%d,", passed);
    printf("\"identity_swaps_denied\":%llu,",
           (unsigned long long)swap_denied);
    printf("\"identity_swaps_accepted\":%llu,",
           (unsigned long long)swap_accepted);
    printf("\"reregister_swap_denied\":%llu,",
           (unsigned long long)reregister_denied);
    printf("\"rename_owned_allowed\":%llu,",
           (unsigned long long)rename_owned_allowed);
    printf("\"rename_cross_denied\":%llu,",
           (unsigned long long)rename_cross_denied);
    printf("\"cross_task_accepts\":%llu,",
           (unsigned long long)cross_accepts);
    printf("\"released_not_owned\":%llu,",
           (unsigned long long)released_not_owned);
    printf("\"failures\":%d", g_failures);
    printf("},");
    printf("\"passed\":%s}\n", ok ? "true" : "false");

    wubu_os_rmdir_destroy(&ctx);
    rm_tree(root);
    return ok ? 0 : 1;
}

/*
 * test_wubu_os_truncate_hardlink.c -- Regression suite for inode-identified
 * ownership and hard-link fail-closed policy in wubu_os_truncate.
 *
 * Confirmed weakness before the fix: ownership was keyed only by canonical
 * path, so a task could hard-link another task's owned file into its own view,
 * claim the alias, and truncate the shared inode. This suite makes that
 * acceptance count strictly zero and also checks the configurable
 * reject_hardlinks gate on the opened descriptor.
 */
#include "wubu_os_truncate.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static int g_total = 0;
static int g_failed = 0;
static int g_checks = 0;

static void check(bool cond, const char *name)
{
    g_total++;
    g_checks++;
    if (!cond) {
        g_failed++;
        fprintf(stderr, "FAIL hardlink [%s]\n", name);
    }
}

static bool join_path(char *out, size_t cap, const char *dir, const char *name)
{
    int n = snprintf(out, cap, "%s/%s", dir, name);
    return n >= 0 && (size_t)n < cap;
}

static bool write_file(const char *path, const char *content)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    size_t len = strlen(content);
    bool ok = fwrite(content, 1u, len, fp) == len;
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static long long file_size(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (long long)st.st_size;
}

/* reject_hardlinks disabled: ownership must still be enforced by inode. */
static bool inode_ownership_case(const char *root)
{
    char ws_a[WUBU_OS_TRUNCATE_PATH_MAX];
    char ws_b[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!join_path(ws_a, sizeof(ws_a), root, "a") ||
        !join_path(ws_b, sizeof(ws_b), root, "b")) return false;
    if (mkdir(ws_a, 0700) != 0 || mkdir(ws_b, 0700) != 0) return false;

    char owned[WUBU_OS_TRUNCATE_PATH_MAX];
    char alias[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!join_path(owned, sizeof(owned), ws_a, "owned.txt") ||
        !join_path(alias, sizeof(alias), ws_b, "alias.txt")) return false;
    if (!write_file(owned, "0123456789")) return false;
    if (link(owned, alias) != 0) return false;

    WuBuOSTruncateCfg cfg;
    wubu_os_truncate_default_cfg(&cfg);
    cfg.reject_hardlinks = false;
    WuBuOSTruncateMediator m;
    if (wubu_os_truncate_init(&m, &cfg) != WUBU_OS_TRUNCATE_OK) return false;
    bool setup = wubu_os_truncate_add_view(&m, "taskA", ws_a) ==
                     WUBU_OS_TRUNCATE_OK &&
                 wubu_os_truncate_add_view(&m, "taskB", ws_b) ==
                     WUBU_OS_TRUNCATE_OK &&
                 wubu_os_truncate_claim_file(&m, "taskA", owned) ==
                     WUBU_OS_TRUNCATE_OK;

    bool claim_denied =
        wubu_os_truncate_claim_file(&m, "taskB", alias) ==
        WUBU_OS_TRUNCATE_EDENIED;

    WuBuOSTruncateDecision d;
    memset(&d, 0, sizeof(d));
    int rc = wubu_os_truncate_apply(&m, "taskB", alias, 1u, &d);
    bool apply_denied = rc == WUBU_OS_TRUNCATE_EDENIED &&
                        d.verdict == WUBU_OS_TRUNCATE_VERDICT_DENY &&
                        d.reason == WUBU_OS_TRUNCATE_REASON_CROSS_TASK;
    bool untouched = file_size(owned) == 10;

    WuBuOSTruncateDecision own;
    memset(&own, 0, sizeof(own));
    bool owner_ok = wubu_os_truncate_apply(&m, "taskA", owned, 4u, &own) ==
                        WUBU_OS_TRUNCATE_OK &&
                    file_size(owned) == 4;

    WuBuOSTruncateStats st;
    wubu_os_truncate_stats(&m, &st);
    wubu_os_truncate_destroy(&m);
    return setup && claim_denied && apply_denied && untouched && owner_ok &&
           st.cross_task_truncate_accept_count == 0u;
}

/* Default policy: a file with st_nlink > 1 is refused for every task. */
static bool reject_hardlinks_case(const char *root)
{
    char ws_a[WUBU_OS_TRUNCATE_PATH_MAX];
    char ws_b[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!join_path(ws_a, sizeof(ws_a), root, "a") ||
        !join_path(ws_b, sizeof(ws_b), root, "b")) return false;
    if (mkdir(ws_a, 0700) != 0 || mkdir(ws_b, 0700) != 0) return false;

    char owned[WUBU_OS_TRUNCATE_PATH_MAX];
    char alias[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!join_path(owned, sizeof(owned), ws_a, "owned.txt") ||
        !join_path(alias, sizeof(alias), ws_b, "alias.txt")) return false;
    if (!write_file(owned, "abcdefghij")) return false;

    WuBuOSTruncateCfg cfg;
    wubu_os_truncate_default_cfg(&cfg);
    if (!cfg.reject_hardlinks) return false;
    WuBuOSTruncateMediator m;
    if (wubu_os_truncate_init(&m, &cfg) != WUBU_OS_TRUNCATE_OK) return false;
    bool setup = wubu_os_truncate_add_view(&m, "taskA", ws_a) ==
                     WUBU_OS_TRUNCATE_OK &&
                 wubu_os_truncate_add_view(&m, "taskB", ws_b) ==
                     WUBU_OS_TRUNCATE_OK &&
                 wubu_os_truncate_claim_file(&m, "taskA", owned) ==
                     WUBU_OS_TRUNCATE_OK;
    if (link(owned, alias) != 0) {
        wubu_os_truncate_destroy(&m);
        return false;
    }

    WuBuOSTruncateDecision d;
    memset(&d, 0, sizeof(d));
    int rc = wubu_os_truncate_apply(&m, "taskA", owned, 4u, &d);
    bool denied_hardlink = rc == WUBU_OS_TRUNCATE_EDENIED &&
                           d.reason == WUBU_OS_TRUNCATE_REASON_HARDLINK;
    bool untouched = file_size(owned) == 10;
    bool alias_claim_denied =
        wubu_os_truncate_claim_file(&m, "taskB", alias) ==
        WUBU_OS_TRUNCATE_EDENIED;

    (void)unlink(alias);
    WuBuOSTruncateDecision d2;
    memset(&d2, 0, sizeof(d2));
    bool after_unlink_ok =
        wubu_os_truncate_apply(&m, "taskA", owned, 4u, &d2) ==
            WUBU_OS_TRUNCATE_OK &&
        file_size(owned) == 4;
    wubu_os_truncate_destroy(&m);
    return setup && denied_hardlink && untouched && alias_claim_denied &&
           after_unlink_ok;
}

/* A hard link to an outside secret cannot be claimed or truncated. */
static bool outside_hardlink_case(const char *root)
{
    char ws_a[WUBU_OS_TRUNCATE_PATH_MAX];
    char outside[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!join_path(ws_a, sizeof(ws_a), root, "a") ||
        !join_path(outside, sizeof(outside), root, "outside")) return false;
    if (mkdir(ws_a, 0700) != 0 || mkdir(outside, 0700) != 0) return false;

    char secret[WUBU_OS_TRUNCATE_PATH_MAX];
    char alias[WUBU_OS_TRUNCATE_PATH_MAX];
    if (!join_path(secret, sizeof(secret), outside, "secret.txt") ||
        !join_path(alias, sizeof(alias), ws_a, "alias.txt")) return false;
    if (!write_file(secret, "secretdata")) return false;
    if (link(secret, alias) != 0) return false;

    WuBuOSTruncateCfg cfg;
    wubu_os_truncate_default_cfg(&cfg);
    WuBuOSTruncateMediator m;
    if (wubu_os_truncate_init(&m, &cfg) != WUBU_OS_TRUNCATE_OK) return false;
    bool setup = wubu_os_truncate_add_view(&m, "taskA", ws_a) ==
                 WUBU_OS_TRUNCATE_OK;
    bool claim_denied =
        wubu_os_truncate_claim_file(&m, "taskA", alias) ==
        WUBU_OS_TRUNCATE_EDENIED;
    WuBuOSTruncateDecision d;
    memset(&d, 0, sizeof(d));
    bool apply_denied =
        wubu_os_truncate_apply(&m, "taskA", alias, 1u, &d) ==
            WUBU_OS_TRUNCATE_EDENIED &&
        file_size(secret) == 10;
    wubu_os_truncate_destroy(&m);
    return setup && claim_denied && apply_denied;
}

int main(void)
{
    char tmpl_a[] = "/tmp/wubu_trunc_hl_a_XXXXXX";
    char tmpl_b[] = "/tmp/wubu_trunc_hl_b_XXXXXX";
    char tmpl_c[] = "/tmp/wubu_trunc_hl_c_XXXXXX";
    char *root_a = mkdtemp(tmpl_a);
    char *root_b = mkdtemp(tmpl_b);
    char *root_c = mkdtemp(tmpl_c);
    check(root_a != NULL, "workspace_a_created");
    check(root_b != NULL, "workspace_b_created");
    check(root_c != NULL, "workspace_c_created");

    bool inode_ok = root_a && inode_ownership_case(root_a);
    bool nlink_ok = root_b && reject_hardlinks_case(root_b);
    bool outside_ok = root_c && outside_hardlink_case(root_c);
    check(inode_ok, "inode_ownership_blocks_cross_task_hardlink");
    check(nlink_ok, "reject_hardlinks_fails_closed_then_recovers");
    check(outside_ok, "outside_hardlink_never_claimed_or_truncated");

    int alias_accept = inode_ok ? 0 : 1;
    int nlink_accept = nlink_ok ? 0 : 1;
    int outside_accept = outside_ok ? 0 : 1;

    printf("truncate hardlink contract: passed=%d/%d checks=%d failures=%d\n",
           g_total - g_failed, g_total, g_checks, g_failed);
    printf("truncate hardlink policy: alias_accept=%d nlink_accept=%d "
           "outside_hardlink_accept=%d\n",
           alias_accept, nlink_accept, outside_accept);

    bool passed = g_failed == 0 && g_total == g_checks &&
                  alias_accept == 0 && nlink_accept == 0 &&
                  outside_accept == 0;
    return passed ? 0 : 1;
}

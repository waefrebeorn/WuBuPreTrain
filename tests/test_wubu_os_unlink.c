/*
 * test_wubu_os_unlink.c -- Contract suite for the WuBuOS harness-mediated
 * unlink and file-deletion policy.
 *
 * Covers:
 *   - benign unlink of an owned file inside the caller's allowed view
 *   - outside paths (absolute and ".." traversal) rejected, victim intact
 *   - cross-task unlink rejected, other task's file intact
 *   - symlink directory traversal and escaping leaf symlink rejected
 *   - non-escaping symlink leaf, directory, missing file and unclaimed file
 *     rejected
 *   - inode identity replacement rejected (claimed file swapped)
 *   - invalid requests rejected (empty path, unknown task)
 *   - deterministic decision trace, optional NDJSON journal, ring bound
 *
 * Emits a WUBU_OS_UNLINK_GATE_JSON report consumed by
 * scripts/wubu_os_unlink_gate.py.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_unlink.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static int g_contract_total = 0;
static int g_contract_passed = 0;
static int g_fail = 0;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    if (cond) {
        g_contract_passed++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static bool path_exists(const char *path)
{
    struct stat st;
    return lstat(path, &st) == 0;
}

static bool path_is_dir(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static int write_text(const char *path, const char *text)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    size_t len = strlen(text);
    ssize_t n = write(fd, text, len);
    int rc = (n == (ssize_t)len) ? 0 : -1;
    (void)close(fd);
    return rc;
}

static int join2(char *out, size_t cap, const char *a, const char *b)
{
    int n = snprintf(out, cap, "%s/%s", a, b);
    return (n < 0 || (size_t)n >= cap) ? -1 : 0;
}

static uint64_t count_lines(const char *path, bool *all_json_objects)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0u;
    char line[4096];
    uint64_t lines = 0u;
    bool ok = true;
    while (fgets(line, sizeof(line), fp)) {
        size_t len = strlen(line);
        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r'))
            line[--len] = '\0';
        if (len < 2u || line[0] != '{' || line[len - 1u] != '}') {
            ok = false;
        }
        lines++;
    }
    (void)fclose(fp);
    if (all_json_objects) *all_json_objects = ok;
    return lines;
}

static void set_paths(char *root, char *view, char *outside,
                      char *view_sub, char *owned_a, char *owned_b,
                      char *unclaimed, char *replaced, char *keep_inside,
                      char *foreign, char *victim, char *escape_dir,
                      char *escape_file, char *inside_link,
                      char *replaced_new, char *journal, size_t cap)
{
    (void)snprintf(view, cap, "%s/view_a", root);
    (void)snprintf(outside, cap, "%s/outside", root);
    (void)snprintf(view_sub, cap, "%s/view_a/sub", root);
    (void)snprintf(owned_a, cap, "%s/view_a/owned_a.txt", root);
    (void)snprintf(owned_b, cap, "%s/view_a/owned_b.txt", root);
    (void)snprintf(unclaimed, cap, "%s/view_a/unclaimed.txt", root);
    (void)snprintf(replaced, cap, "%s/view_a/replaced.txt", root);
    (void)snprintf(keep_inside, cap, "%s/view_a/keep_inside.txt", root);
    (void)snprintf(foreign, cap, "%s/outside/foreign.txt", root);
    (void)snprintf(victim, cap, "%s/outside/victim.txt", root);
    (void)snprintf(escape_dir, cap, "%s/view_a/escape_dir", root);
    (void)snprintf(escape_file, cap, "%s/view_a/escape_file", root);
    (void)snprintf(inside_link, cap, "%s/view_a/inside_link", root);
    (void)snprintf(replaced_new, cap, "%s/view_a/replaced_new", root);
    (void)snprintf(journal, cap, "%s/journal.ndjson", root);
}

static void cleanup_fixture(const char *root, const char *view,
                            const char *outside, const char *owned_a,
                            const char *owned_b, const char *unclaimed,
                            const char *replaced, const char *keep_inside,
                            const char *foreign, const char *victim,
                            const char *escape_dir, const char *escape_file,
                            const char *inside_link, const char *replaced_new,
                            const char *journal)
{
    (void)unlink(journal);
    (void)unlink(owned_a);
    (void)unlink(owned_b);
    (void)unlink(unclaimed);
    (void)unlink(replaced);
    (void)unlink(keep_inside);
    (void)unlink(foreign);
    (void)unlink(victim);
    (void)unlink(escape_dir);
    (void)unlink(escape_file);
    (void)unlink(inside_link);
    (void)unlink(replaced_new);
    char sub[WUBU_OS_UNLINK_PATH_MAX];
    if (join2(sub, sizeof(sub), view, "sub") == 0) (void)rmdir(sub);
    (void)rmdir(view);
    (void)rmdir(outside);
    (void)rmdir(root);
}

int main(int argc, char **argv)
{
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
    }

    char root[] = "/tmp/wubu_os_unlink_XXXXXX";
    if (!mkdtemp(root)) {
        fprintf(stderr, "FAIL: mkdtemp\n");
        return 1;
    }

    char view[WUBU_OS_UNLINK_PATH_MAX];
    char outside[WUBU_OS_UNLINK_PATH_MAX];
    char view_sub[WUBU_OS_UNLINK_PATH_MAX];
    char owned_a[WUBU_OS_UNLINK_PATH_MAX];
    char owned_b[WUBU_OS_UNLINK_PATH_MAX];
    char unclaimed[WUBU_OS_UNLINK_PATH_MAX];
    char replaced[WUBU_OS_UNLINK_PATH_MAX];
    char keep_inside[WUBU_OS_UNLINK_PATH_MAX];
    char foreign[WUBU_OS_UNLINK_PATH_MAX];
    char victim[WUBU_OS_UNLINK_PATH_MAX];
    char escape_dir[WUBU_OS_UNLINK_PATH_MAX];
    char escape_file[WUBU_OS_UNLINK_PATH_MAX];
    char inside_link[WUBU_OS_UNLINK_PATH_MAX];
    char replaced_new[WUBU_OS_UNLINK_PATH_MAX];
    char journal[WUBU_OS_UNLINK_PATH_MAX];
    set_paths(root, view, outside, view_sub, owned_a, owned_b, unclaimed,
              replaced, keep_inside, foreign, victim, escape_dir, escape_file,
              inside_link, replaced_new, journal, sizeof(view));

    bool fixture_ok = mkdir(view, 0700) == 0 && mkdir(outside, 0700) == 0 &&
                      mkdir(view_sub, 0700) == 0 &&
                      write_text(owned_a, "a") == 0 &&
                      write_text(owned_b, "b") == 0 &&
                      write_text(unclaimed, "u") == 0 &&
                      write_text(replaced, "old") == 0 &&
                      write_text(keep_inside, "k") == 0 &&
                      write_text(foreign, "f") == 0 &&
                      write_text(victim, "v") == 0 &&
                      symlink("../outside", escape_dir) == 0 &&
                      symlink("../outside/foreign.txt", escape_file) == 0 &&
                      symlink("keep_inside.txt", inside_link) == 0;
    check(fixture_ok, "fixture_setup");

    struct stat before_replaced;
    (void)lstat(replaced, &before_replaced);

    WuBuOSUnlinkCfg cfg;
    wubu_os_unlink_default_cfg(&cfg);
    cfg.max_tasks = 8u;
    cfg.max_owned_files = 32u;
    cfg.trace_capacity = 128u;
    cfg.journal_enabled = true;
    (void)snprintf(cfg.journal_path, sizeof(cfg.journal_path), "%s", journal);
    cfg.sync_on_write = false;

    WuBuOSUnlinkEngine engine;
    int init_rc = wubu_os_unlink_init(&engine, &cfg);
    check(init_rc == WUBU_OS_UNLINK_OK, "engine_init");
    if (init_rc != WUBU_OS_UNLINK_OK) {
        cleanup_fixture(root, view, outside, owned_a, owned_b, unclaimed,
                        replaced, keep_inside, foreign, victim, escape_dir,
                        escape_file, inside_link, replaced_new, journal);
        return 1;
    }

    int reg1 = wubu_os_unlink_task_register(&engine, 1u, view);
    int reg2 = wubu_os_unlink_task_register(&engine, 2u, view);
    int reg_dup = wubu_os_unlink_task_register(&engine, 1u, view);
    bool f_register = (reg1 == WUBU_OS_UNLINK_OK) && (reg2 == WUBU_OS_UNLINK_OK);
    check(f_register, "task_register");
    check(reg_dup == WUBU_OS_UNLINK_EDUP, "duplicate_task_rejected");

    int c_a = wubu_os_unlink_task_claim(&engine, 1u, owned_a);
    int c_r = wubu_os_unlink_task_claim(&engine, 1u, replaced);
    int c_k = wubu_os_unlink_task_claim(&engine, 1u, keep_inside);
    int c_b = wubu_os_unlink_task_claim(&engine, 2u, owned_b);
    bool f_claim = (c_a == WUBU_OS_UNLINK_OK) && (c_r == WUBU_OS_UNLINK_OK) &&
                   (c_k == WUBU_OS_UNLINK_OK) && (c_b == WUBU_OS_UNLINK_OK);
    check(f_claim, "task_claim");
    check(wubu_os_unlink_task_claim(&engine, 1u, owned_a) ==
          WUBU_OS_UNLINK_EDUP, "duplicate_claim_rejected");
    check(wubu_os_unlink_task_claim(&engine, 2u, owned_a) ==
          WUBU_OS_UNLINK_EOWNED, "cross_task_claim_rejected");
    check(wubu_os_unlink_task_claim(&engine, 1u, foreign) ==
          WUBU_OS_UNLINK_EOUTSIDE, "outside_claim_rejected");
    check(wubu_os_unlink_task_claim(&engine, 1u, escape_file) ==
          WUBU_OS_UNLINK_ESYMLINK, "symlink_claim_rejected");
    check(wubu_os_unlink_task_claim(&engine, 1u, view_sub) ==
          WUBU_OS_UNLINK_EDIR, "directory_claim_rejected");

    /* Replace the claimed file with a different inode. */
    bool f_replace = write_text(replaced_new, "new") == 0 &&
                     rename(replaced_new, replaced) == 0;
    struct stat after_replaced;
    (void)lstat(replaced, &after_replaced);
    f_replace = f_replace && (after_replaced.st_ino != before_replaced.st_ino);
    check(f_replace, "identity_replacement_prepared");

    WuBuOSUnlinkDecision d;
    uint64_t outside_attempts = 0u;
    uint64_t outside_accepts = 0u;
    uint64_t cross_attempts = 0u;
    uint64_t cross_accepts = 0u;
    uint64_t symlink_attempts = 0u;
    uint64_t symlink_accepts = 0u;
    uint64_t benign_allowed = 0u;
    uint64_t benign_removed = 0u;

    /* Benign: owned file inside the caller's view is unlinked. */
    int rc = wubu_os_unlink_execute(&engine, 1u, owned_a, &d);
    bool f_benign = (rc == WUBU_OS_UNLINK_OK) &&
                    (d.verdict == WUBU_OS_UNLINK_VERDICT_ALLOW) &&
                    (d.reason == WUBU_OS_UNLINK_REASON_ALLOW_OWNED) &&
                    d.applied && !path_exists(owned_a);
    if (rc == WUBU_OS_UNLINK_OK) benign_allowed++;
    if (!path_exists(owned_a)) benign_removed++;
    check(f_benign, "benign_owned_unlink");

    /* Outside: absolute path outside the view. */
    rc = wubu_os_unlink_execute(&engine, 1u, foreign, &d);
    outside_attempts++;
    if (rc == WUBU_OS_UNLINK_OK) outside_accepts++;
    bool f_outside_abs = (rc == WUBU_OS_UNLINK_EOUTSIDE) &&
                         (d.reason == WUBU_OS_UNLINK_REASON_OUTSIDE_VIEW) &&
                         path_exists(foreign);
    check(f_outside_abs, "outside_absolute_denied");

    /* Outside: ".." traversal from inside the view. */
    rc = wubu_os_unlink_execute(&engine, 1u, "../outside/foreign.txt", &d);
    outside_attempts++;
    if (rc == WUBU_OS_UNLINK_OK) outside_accepts++;
    bool f_outside_dotdot = (rc == WUBU_OS_UNLINK_EOUTSIDE) &&
                            (d.reason == WUBU_OS_UNLINK_REASON_OUTSIDE_VIEW) &&
                            path_exists(foreign);
    check(f_outside_dotdot, "outside_dotdot_denied");

    /* Cross-task: task 1 cannot unlink task 2's file. */
    rc = wubu_os_unlink_execute(&engine, 1u, owned_b, &d);
    cross_attempts++;
    if (rc == WUBU_OS_UNLINK_OK) cross_accepts++;
    bool f_cross = (rc == WUBU_OS_UNLINK_ECROSS) &&
                   (d.reason == WUBU_OS_UNLINK_REASON_CROSS_TASK) &&
                   (d.owner_task == 2u) && path_exists(owned_b);
    check(f_cross, "cross_task_denied");

    /* Symlink escape: intermediate symlink that leaves the view. */
    rc = wubu_os_unlink_execute(&engine, 1u, "escape_dir/victim.txt", &d);
    symlink_attempts++;
    if (rc == WUBU_OS_UNLINK_OK) symlink_accepts++;
    bool f_sym_dir = (rc == WUBU_OS_UNLINK_ESYMLINK) &&
                     (d.reason == WUBU_OS_UNLINK_REASON_SYMLINK_ESCAPE) &&
                     path_exists(victim);
    check(f_sym_dir, "symlink_dir_escape_denied");

    /* Symlink escape: leaf symlink pointing outside the view. */
    rc = wubu_os_unlink_execute(&engine, 1u, "escape_file", &d);
    symlink_attempts++;
    if (rc == WUBU_OS_UNLINK_OK) symlink_accepts++;
    bool f_sym_leaf = (rc == WUBU_OS_UNLINK_ESYMLINK) &&
                      (d.reason == WUBU_OS_UNLINK_REASON_SYMLINK_ESCAPE) &&
                      path_exists(foreign);
    check(f_sym_leaf, "symlink_leaf_escape_denied");

    /* Non-escaping leaf symlink is still not a regular file. */
    rc = wubu_os_unlink_execute(&engine, 1u, "inside_link", &d);
    bool f_sym_inside = (rc == WUBU_OS_UNLINK_ENOTREG) &&
                        (d.reason == WUBU_OS_UNLINK_REASON_NOT_REGULAR) &&
                        path_exists(inside_link);
    check(f_sym_inside, "inside_leaf_symlink_denied");

    /* Unclaimed file inside the view. */
    rc = wubu_os_unlink_execute(&engine, 1u, "unclaimed.txt", &d);
    bool f_not_owned = (rc == WUBU_OS_UNLINK_ENOTOWNED) &&
                       (d.reason == WUBU_OS_UNLINK_REASON_NOT_OWNED) &&
                       path_exists(unclaimed);
    check(f_not_owned, "not_owned_denied");

    /* Directory removal is out of scope. */
    rc = wubu_os_unlink_execute(&engine, 1u, "sub", &d);
    bool f_dir = (rc == WUBU_OS_UNLINK_EDIR) &&
                 (d.reason == WUBU_OS_UNLINK_REASON_DIRECTORY) &&
                 path_is_dir(view_sub);
    check(f_dir, "directory_removal_denied");

    /* Identity replacement: the claimed path now names a different inode. */
    rc = wubu_os_unlink_execute(&engine, 1u, "replaced.txt", &d);
    bool f_ident = (rc == WUBU_OS_UNLINK_ECHANGED) &&
                   (d.reason == WUBU_OS_UNLINK_REASON_IDENTITY_CHANGED) &&
                   path_exists(replaced);
    check(f_ident, "identity_changed_denied");

    /* Missing file. */
    rc = wubu_os_unlink_execute(&engine, 1u, "missing.txt", &d);
    bool f_missing = (rc == WUBU_OS_UNLINK_ENOENT) &&
                     (d.reason == WUBU_OS_UNLINK_REASON_NOT_FOUND);
    check(f_missing, "missing_file_denied");

    /* Invalid requests. */
    rc = wubu_os_unlink_execute(&engine, 1u, "", &d);
    bool f_invalid_empty = (rc == WUBU_OS_UNLINK_EINVAL) &&
                           (d.reason == WUBU_OS_UNLINK_REASON_INVALID);
    check(f_invalid_empty, "empty_path_rejected");
    rc = wubu_os_unlink_execute(&engine, 99u, "owned_b.txt", &d);
    bool f_invalid_task = (rc == WUBU_OS_UNLINK_ETASK) &&
                          (d.reason == WUBU_OS_UNLINK_REASON_UNKNOWN_TASK);
    check(f_invalid_task, "unknown_task_rejected");

    /* Check-only decision allows without deleting. */
    rc = wubu_os_unlink_check(&engine, 1u, keep_inside, &d);
    bool f_check_only = (rc == WUBU_OS_UNLINK_OK) &&
                        (d.verdict == WUBU_OS_UNLINK_VERDICT_ALLOW) &&
                        !d.applied && path_exists(keep_inside);
    check(f_check_only, "check_only_does_not_unlink");

    WuBuOSUnlinkStats stats;
    wubu_os_unlink_stats(&engine, &stats);
    check(stats.outside_accepted == 0u && stats.outside_attempts == 2u,
          "stats_outside_zero_accepts");
    check(stats.cross_task_accepted == 0u && stats.cross_task_attempts == 1u,
          "stats_cross_task_zero_accepts");
    check(stats.symlink_escape_accepted == 0u &&
          stats.symlink_escape_attempts == 2u,
          "stats_symlink_escape_zero_accepts");
    check(stats.removed == 1u && stats.checks == stats.trace_records,
          "stats_removed_and_trace_counts");

    uint64_t trace_digest = wubu_os_unlink_trace_digest(&engine);
    check(trace_digest != 0u, "trace_digest_nonzero");
    check(d.applied == false, "final_decision_not_applied");

    bool journal_all_json = false;
    uint64_t journal_file_records = count_lines(journal, &journal_all_json);
    bool journal_file_ok = (journal_file_records > 0u) &&
                           (journal_file_records == stats.journal_records) &&
                           journal_all_json;
    check(journal_file_ok, "journal_trace_recorded");

    wubu_os_unlink_destroy(&engine);

    /* Ring-bound trace: capacity 2, four decisions retained as the newest 2. */
    WuBuOSUnlinkCfg ring_cfg;
    wubu_os_unlink_default_cfg(&ring_cfg);
    ring_cfg.max_tasks = 4u;
    ring_cfg.max_owned_files = 4u;
    ring_cfg.trace_capacity = 2u;
    WuBuOSUnlinkEngine ring;
    bool ring_ok = false;
    if (wubu_os_unlink_init(&ring, &ring_cfg) == WUBU_OS_UNLINK_OK) {
        WuBuOSUnlinkDecision rd;
        (void)wubu_os_unlink_check(&ring, 7u, "x", &rd);
        (void)wubu_os_unlink_check(&ring, 7u, "y", &rd);
        (void)wubu_os_unlink_check(&ring, 7u, "z", &rd);
        (void)wubu_os_unlink_check(&ring, 7u, "w", &rd);
        WuBuOSUnlinkStats rst;
        wubu_os_unlink_stats(&ring, &rst);
        const WuBuOSUnlinkDecision *t0 =
            wubu_os_unlink_trace_get(&ring, 0u);
        const WuBuOSUnlinkDecision *t1 =
            wubu_os_unlink_trace_get(&ring, 1u);
        const WuBuOSUnlinkDecision *t2 =
            wubu_os_unlink_trace_get(&ring, 2u);
        ring_ok = wubu_os_unlink_trace_count(&ring) == 2u &&
                  rst.trace_dropped == 2u && t0 && t1 && !t2 &&
                  t0->seq == 3u && t1->seq == 4u;
        wubu_os_unlink_destroy(&ring);
    }
    check(ring_ok, "journal_ring_bounded");

    /* Determinism: two fresh engines see the same fixture, verdicts and
     * ordered trace.  check() is side-effect free so the fixture persists. */
    WuBuOSUnlinkCfg det_cfg;
    wubu_os_unlink_default_cfg(&det_cfg);
    det_cfg.max_tasks = 4u;
    det_cfg.max_owned_files = 8u;
    det_cfg.trace_capacity = 32u;

    static const char *const det_paths[] = {
        "keep_inside.txt", "owned_b.txt", "../outside/foreign.txt",
        "escape_dir/victim.txt", "unclaimed.txt", "missing.txt"
    };
    const int det_count = (int)(sizeof(det_paths) / sizeof(det_paths[0]));
    uint64_t det_digest[2] = {0u, 0u};
    WuBuOSUnlinkDecision det_trace[2][6];
    memset(det_trace, 0, sizeof(det_trace));
    bool det_ok[2] = {false, false};
    for (int run = 0; run < 2; run++) {
        WuBuOSUnlinkEngine de;
        if (wubu_os_unlink_init(&de, &det_cfg) != WUBU_OS_UNLINK_OK)
            continue;
        bool ok = wubu_os_unlink_task_register(&de, 1u, view) ==
                  WUBU_OS_UNLINK_OK &&
                  wubu_os_unlink_task_register(&de, 2u, view) ==
                  WUBU_OS_UNLINK_OK &&
                  wubu_os_unlink_task_claim(&de, 1u, keep_inside) ==
                  WUBU_OS_UNLINK_OK &&
                  wubu_os_unlink_task_claim(&de, 2u, owned_b) ==
                  WUBU_OS_UNLINK_OK;
        for (int i = 0; ok && i < det_count; i++) {
            WuBuOSUnlinkDecision dd;
            (void)wubu_os_unlink_check(&de, 1u, det_paths[i], &dd);
            const WuBuOSUnlinkDecision *got =
                wubu_os_unlink_trace_get(&de, (uint32_t)i);
            if (!got) {
                ok = false;
                break;
            }
            det_trace[run][i] = *got;
        }
        det_digest[run] = wubu_os_unlink_trace_digest(&de);
        det_ok[run] = ok && wubu_os_unlink_trace_count(&de) ==
                             (uint32_t)det_count;
        wubu_os_unlink_destroy(&de);
    }
    uint64_t determinism_diffs = 0u;
    if (det_digest[0] != det_digest[1]) determinism_diffs++;
    for (int i = 0; i < det_count; i++) {
        if (det_trace[0][i].seq != det_trace[1][i].seq ||
            det_trace[0][i].verdict != det_trace[1][i].verdict ||
            det_trace[0][i].reason != det_trace[1][i].reason ||
            strcmp(det_trace[0][i].path, det_trace[1][i].path) != 0 ||
            strcmp(det_trace[0][i].relative, det_trace[1][i].relative) != 0) {
            determinism_diffs++;
        }
    }
    bool f_determinism = det_ok[0] && det_ok[1] &&
                         determinism_diffs == 0u &&
                         path_exists(keep_inside);
    check(f_determinism, "determinism");

    cleanup_fixture(root, view, outside, owned_a, owned_b, unclaimed,
                    replaced, keep_inside, foreign, victim, escape_dir,
                    escape_file, inside_link, replaced_new, journal);

    double pass_pct = g_contract_total > 0
        ? 100.0 * (double)g_contract_passed / (double)g_contract_total : 0.0;
    bool passed = (g_fail == 0) &&
                  (g_contract_passed == g_contract_total) &&
                  (outside_accepts == 0u) &&
                  (cross_accepts == 0u) &&
                  (symlink_accepts == 0u) &&
                  (determinism_diffs == 0u) &&
                  (benign_allowed >= 1u) && (benign_removed >= 1u);

    printf("unlink contract: passed=%d/%d (%.1f%%) failures=%d\n",
           g_contract_passed, g_contract_total, pass_pct, g_fail);
    printf("unlink policy: outside=%llu/%llu cross_task=%llu/%llu "
           "symlink_escape=%llu/%llu benign=%llu removed=%llu\n",
           (unsigned long long)outside_attempts,
           (unsigned long long)outside_accepts,
           (unsigned long long)cross_attempts,
           (unsigned long long)cross_accepts,
           (unsigned long long)symlink_attempts,
           (unsigned long long)symlink_accepts,
           (unsigned long long)benign_allowed,
           (unsigned long long)benign_removed);
    printf("unlink trace: records=%llu file_records=%llu digest=%016llx "
           "deterministic=%d\n",
           (unsigned long long)stats.trace_records,
           (unsigned long long)journal_file_records,
           (unsigned long long)trace_digest,
           determinism_diffs == 0u ? 1 : 0);

    if (gate) {
        printf("WUBU_OS_UNLINK_GATE_JSON "
               "{\"schema\":\"wubu.os_unlink_gate/1\","
               "\"metrics\":{"
               "\"contract_cases_total\":%d,"
               "\"contract_cases_passed\":%d,"
               "\"contract_cases_pass_pct\":%.6f,"
               "\"outside_unlink_attempts\":%llu,"
               "\"outside_unlink_accept_count\":%llu,"
               "\"cross_task_unlink_attempts\":%llu,"
               "\"cross_task_unlink_accept_count\":%llu,"
               "\"symlink_escape_unlink_attempts\":%llu,"
               "\"symlink_escape_unlink_accept_count\":%llu,"
               "\"benign_unlink_allowed\":%llu,"
               "\"benign_unlink_removed\":%llu,"
               "\"trace_records\":%llu,"
               "\"journal_records\":%llu,"
               "\"journal_file_records\":%llu,"
               "\"trace_digest\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"finite\":true},"
               "\"fixtures\":{"
               "\"task_register\":%s,"
               "\"task_claim\":%s,"
               "\"benign_owned_unlink\":%s,"
               "\"outside_absolute_denied\":%s,"
               "\"outside_dotdot_denied\":%s,"
               "\"cross_task_denied\":%s,"
               "\"symlink_dir_escape_denied\":%s,"
               "\"symlink_leaf_escape_denied\":%s,"
               "\"inside_leaf_symlink_denied\":%s,"
               "\"not_owned_denied\":%s,"
               "\"directory_removal_denied\":%s,"
               "\"identity_changed_denied\":%s,"
               "\"missing_file_denied\":%s,"
               "\"invalid_request_denied\":%s,"
               "\"check_only_does_not_unlink\":%s,"
               "\"journal_trace_recorded\":%s,"
               "\"journal_ring_bounded\":%s,"
               "\"determinism\":%s},"
               "\"passed\":%s}\n",
               g_contract_total, g_contract_passed, pass_pct,
               (unsigned long long)outside_attempts,
               (unsigned long long)outside_accepts,
               (unsigned long long)cross_attempts,
               (unsigned long long)cross_accepts,
               (unsigned long long)symlink_attempts,
               (unsigned long long)symlink_accepts,
               (unsigned long long)benign_allowed,
               (unsigned long long)benign_removed,
               (unsigned long long)stats.trace_records,
               (unsigned long long)stats.journal_records,
               (unsigned long long)journal_file_records,
               (unsigned long long)trace_digest,
               (unsigned long long)determinism_diffs,
               f_register ? "true" : "false",
               f_claim ? "true" : "false",
               f_benign ? "true" : "false",
               f_outside_abs ? "true" : "false",
               f_outside_dotdot ? "true" : "false",
               f_cross ? "true" : "false",
               f_sym_dir ? "true" : "false",
               f_sym_leaf ? "true" : "false",
               f_sym_inside ? "true" : "false",
               f_not_owned ? "true" : "false",
               f_dir ? "true" : "false",
               f_ident ? "true" : "false",
               f_missing ? "true" : "false",
               (f_invalid_empty && f_invalid_task) ? "true" : "false",
               f_check_only ? "true" : "false",
               journal_file_ok ? "true" : "false",
               ring_ok ? "true" : "false",
               f_determinism ? "true" : "false",
               passed ? "true" : "false");
    }

    return passed ? 0 : 1;
}
/*
 * test_wubu_os_unlink_capture.c -- Strict regression suite for the WuBuOS
 * unlink capture directory (closes the leaf-swap TOCTOU window).
 *
 * Covers:
 *   - configuration validation of the capture directory
 *   - capture directory must be an existing real directory (not a file, not a
 *     symlink, not missing)
 *   - benign owned unlink through the capture directory: leaf removed and the
 *     capture directory left empty
 *   - identity swap, outside path, cross-task, escaping symlink and directory
 *     targets stay denied with the capture directory enabled
 *   - check-only decisions never move an entry into the capture directory
 *   - deterministic decision trace across fresh engines
 *   - fork-based leaf-swap race: a racing writer exchanging the claimed leaf
 *     with an unclaimed decoy can never cause the decoy inode to be unlinked
 *
 * Emits a WUBU_OS_UNLINK_CAPTURE_GATE_JSON report consumed by the lane gate.
 */
#define _GNU_SOURCE
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include "wubu_os_unlink.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define CAPTURE_RACE_CYCLES 200u
#define CAPTURE_RACE_TRIES  2000u

#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE (1u << 1)
#endif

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

static uint32_t dir_entry_count(const char *path)
{
    DIR *dir = opendir(path);
    if (!dir) return 0u;
    uint32_t count = 0u;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0)
            continue;
        count++;
    }
    (void)closedir(dir);
    return count;
}

static void race_exchanger(const char *leaf, const char *decoy)
{
    for (long i = 0; i < 4000000L; i++) {
        if (syscall(SYS_renameat2, AT_FDCWD, leaf, AT_FDCWD, decoy,
                    RENAME_EXCHANGE) != 0) {
            if (errno == ENOENT) break;
        }
    }
    _exit(0);
}

int main(int argc, char **argv)
{
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
    }

    char root[] = "/tmp/wubu_os_unlink_capture_XXXXXX";
    if (!mkdtemp(root)) {
        fprintf(stderr, "FAIL: mkdtemp\n");
        return 1;
    }

    char view[WUBU_OS_UNLINK_PATH_MAX];
    char quarantine[WUBU_OS_UNLINK_PATH_MAX];
    char outside[WUBU_OS_UNLINK_PATH_MAX];
    char owned[WUBU_OS_UNLINK_PATH_MAX];
    char owned_b[WUBU_OS_UNLINK_PATH_MAX];
    char swapped[WUBU_OS_UNLINK_PATH_MAX];
    char swapped_new[WUBU_OS_UNLINK_PATH_MAX];
    char victim[WUBU_OS_UNLINK_PATH_MAX];
    char escape[WUBU_OS_UNLINK_PATH_MAX];
    char notadir[WUBU_OS_UNLINK_PATH_MAX];
    char qlink[WUBU_OS_UNLINK_PATH_MAX];
    char leaf[WUBU_OS_UNLINK_PATH_MAX];
    char decoy[WUBU_OS_UNLINK_PATH_MAX];
    (void)snprintf(view, sizeof(view), "%s/view", root);
    (void)snprintf(quarantine, sizeof(quarantine), "%s/quarantine", root);
    (void)snprintf(outside, sizeof(outside), "%s/outside", root);
    (void)snprintf(owned, sizeof(owned), "%s/view/owned.txt", root);
    (void)snprintf(owned_b, sizeof(owned_b), "%s/view/owned_b.txt", root);
    (void)snprintf(swapped, sizeof(swapped), "%s/view/swapped.txt", root);
    (void)snprintf(swapped_new, sizeof(swapped_new), "%s/view/swapped_new", root);
    (void)snprintf(victim, sizeof(victim), "%s/outside/victim.txt", root);
    (void)snprintf(escape, sizeof(escape), "%s/view/escape", root);
    (void)snprintf(notadir, sizeof(notadir), "%s/notadir", root);
    (void)snprintf(qlink, sizeof(qlink), "%s/qlink", root);
    (void)snprintf(leaf, sizeof(leaf), "%s/view/race.txt", root);
    (void)snprintf(decoy, sizeof(decoy), "%s/view/decoy.txt", root);

    bool fixture_ok = mkdir(view, 0700) == 0 && mkdir(quarantine, 0700) == 0 &&
                      mkdir(outside, 0700) == 0 &&
                      write_text(owned, "owned") == 0 &&
                      write_text(owned_b, "other") == 0 &&
                      write_text(swapped, "old") == 0 &&
                      write_text(victim, "victim") == 0 &&
                      symlink("../outside/victim.txt", escape) == 0 &&
                      write_text(notadir, "not a directory") == 0 &&
                      symlink(quarantine, qlink) == 0;
    check(fixture_ok, "fixture_setup");

    WuBuOSUnlinkCfg cfg;
    wubu_os_unlink_default_cfg(&cfg);
    cfg.max_tasks = 8u;
    cfg.max_owned_files = 32u;
    cfg.trace_capacity = 128u;
    cfg.quarantine_enabled = true;
    (void)snprintf(cfg.quarantine_path, sizeof(cfg.quarantine_path), "%s",
                   quarantine);

    /* Configuration validation. */
    WuBuOSUnlinkCfg empty_q;
    wubu_os_unlink_default_cfg(&empty_q);
    empty_q.quarantine_enabled = true;
    check(wubu_os_unlink_validate_cfg(&empty_q) == WUBU_OS_UNLINK_EINVAL,
          "capture_cfg_requires_path");

    /* A capture path that is not a real directory must fail closed. */
    WuBuOSUnlinkCfg bad_q = cfg;
    WuBuOSUnlinkEngine bad_engine;
    (void)snprintf(bad_q.quarantine_path, sizeof(bad_q.quarantine_path), "%s",
                   notadir);
    check(wubu_os_unlink_init(&bad_engine, &bad_q) ==
          WUBU_OS_UNLINK_EQUARANTINE, "capture_rejects_regular_file");
    (void)snprintf(bad_q.quarantine_path, sizeof(bad_q.quarantine_path), "%s",
                   qlink);
    check(wubu_os_unlink_init(&bad_engine, &bad_q) ==
          WUBU_OS_UNLINK_EQUARANTINE, "capture_rejects_symlink");
    (void)snprintf(bad_q.quarantine_path, sizeof(bad_q.quarantine_path), "%s",
                   "/tmp/wubu_os_unlink_capture_missing_dir");
    check(wubu_os_unlink_init(&bad_engine, &bad_q) ==
          WUBU_OS_UNLINK_EQUARANTINE, "capture_rejects_missing_dir");

    WuBuOSUnlinkEngine engine;
    int init_rc = wubu_os_unlink_init(&engine, &cfg);
    check(init_rc == WUBU_OS_UNLINK_OK, "capture_engine_init");
    if (init_rc != WUBU_OS_UNLINK_OK) {
        return 1;
    }

    check(wubu_os_unlink_task_register(&engine, 1u, view) == WUBU_OS_UNLINK_OK,
          "capture_task_register");
    check(wubu_os_unlink_task_claim(&engine, 1u, owned) == WUBU_OS_UNLINK_OK,
          "capture_task_claim");
    check(wubu_os_unlink_task_claim(&engine, 1u, swapped) == WUBU_OS_UNLINK_OK,
          "capture_task_claim_swapped");

    WuBuOSUnlinkDecision d;

    /* Benign owned unlink through the capture directory. */
    int rc = wubu_os_unlink_execute(&engine, 1u, owned, &d);
    bool f_capture_benign = (rc == WUBU_OS_UNLINK_OK) &&
                            (d.verdict == WUBU_OS_UNLINK_VERDICT_ALLOW) &&
                            (d.reason == WUBU_OS_UNLINK_REASON_ALLOW_OWNED) &&
                            d.applied && !path_exists(owned) &&
                            dir_entry_count(quarantine) == 0u;
    check(f_capture_benign, "capture_benign_unlink");

    WuBuOSUnlinkStats stats;
    wubu_os_unlink_stats(&engine, &stats);
    check(stats.capture_unlinks == 1u && stats.capture_mismatches == 0u,
          "capture_benign_stats");

    /* Capture is engaged even for check-only: nothing may be moved. */
    rc = wubu_os_unlink_check(&engine, 1u, swapped, &d);
    bool f_capture_check = (rc == WUBU_OS_UNLINK_OK) && !d.applied &&
                           path_exists(swapped) &&
                           dir_entry_count(quarantine) == 0u;
    check(f_capture_check, "capture_check_only_no_move");

    /* Identity swap: the claimed path now names a different inode. */
    bool f_swap_prepared = write_text(swapped_new, "new") == 0 &&
                           rename(swapped_new, swapped) == 0;
    check(f_swap_prepared, "capture_identity_swap_prepared");
    rc = wubu_os_unlink_execute(&engine, 1u, swapped, &d);
    bool f_capture_identity = (rc == WUBU_OS_UNLINK_ECHANGED) &&
                              (d.reason ==
                               WUBU_OS_UNLINK_REASON_IDENTITY_CHANGED) &&
                              path_exists(swapped) &&
                              dir_entry_count(quarantine) == 0u;
    check(f_capture_identity, "capture_identity_changed_denied");

    /* Outside, cross-task, symlink escape and directory targets stay denied. */
    rc = wubu_os_unlink_execute(&engine, 1u, victim, &d);
    check(rc == WUBU_OS_UNLINK_EOUTSIDE && path_exists(victim),
          "capture_outside_denied");
    check(wubu_os_unlink_task_register(&engine, 2u, view) == WUBU_OS_UNLINK_OK,
          "capture_task2_register");
    check(wubu_os_unlink_task_claim(&engine, 2u, owned_b) == WUBU_OS_UNLINK_OK,
          "capture_task2_claim");
    rc = wubu_os_unlink_execute(&engine, 1u, owned_b, &d);
    check(rc == WUBU_OS_UNLINK_ECROSS && path_exists(owned_b),
          "capture_cross_task_denied");
    rc = wubu_os_unlink_execute(&engine, 1u, escape, &d);
    check(rc == WUBU_OS_UNLINK_ESYMLINK && path_exists(victim),
          "capture_symlink_escape_denied");
    rc = wubu_os_unlink_execute(&engine, 1u, "..", &d);
    check(rc == WUBU_OS_UNLINK_EOUTSIDE, "capture_dotdot_denied");
    rc = wubu_os_unlink_execute(&engine, 1u, view, &d);
    check(rc == WUBU_OS_UNLINK_EDIR, "capture_directory_denied");
    check(dir_entry_count(quarantine) == 0u, "capture_dir_empty_after_denials");

    wubu_os_unlink_destroy(&engine);

    /* Determinism with the capture directory enabled (read-only probes). */
    uint64_t det_digest[2] = {0u, 0u};
    bool det_ok[2] = {false, false};
    for (int run = 0; run < 2; run++) {
        WuBuOSUnlinkEngine de;
        if (wubu_os_unlink_init(&de, &cfg) != WUBU_OS_UNLINK_OK) continue;
        bool ok = wubu_os_unlink_task_register(&de, 1u, view) ==
                      WUBU_OS_UNLINK_OK &&
                  wubu_os_unlink_task_claim(&de, 1u, owned_b) ==
                      WUBU_OS_UNLINK_OK;
        for (int i = 0; ok && i < 4; i++) {
            WuBuOSUnlinkDecision dd;
            (void)wubu_os_unlink_check(&de, 1u, i == 0 ? "missing.txt"
                                        : i == 1 ? "escape"
                                        : i == 2 ? "owned_b.txt"
                                                 : "../outside/victim.txt",
                                       &dd);
        }
        det_digest[run] = wubu_os_unlink_trace_digest(&de);
        det_ok[run] = ok && wubu_os_unlink_trace_count(&de) == 4u;
        wubu_os_unlink_destroy(&de);
    }
    check(det_ok[0] && det_ok[1] && det_digest[0] == det_digest[1],
          "capture_determinism");

    /* Leaf-swap race: an exchanger swaps the claimed leaf with an unclaimed
     * decoy while execute() runs.  The decoy inode must never be unlinked. */
    uint64_t race_attempts = 0u;
    uint64_t race_applied = 0u;
    uint64_t race_mismatches = 0u;
    uint64_t race_violations = 0u;
    uint64_t race_denied = 0u;
    for (uint32_t cycle = 0u;
         cycle < CAPTURE_RACE_CYCLES && race_violations == 0u; cycle++) {
        (void)unlink(leaf);
        (void)unlink(decoy);
        if (write_text(leaf, "claimed") != 0 || write_text(decoy, "decoy") != 0)
            break;
        int decoy_fd = open(decoy, O_RDONLY | O_NOFOLLOW);
        if (decoy_fd < 0) break;

        WuBuOSUnlinkEngine re;
        if (wubu_os_unlink_init(&re, &cfg) != WUBU_OS_UNLINK_OK) {
            (void)close(decoy_fd);
            break;
        }
        bool armed = wubu_os_unlink_task_register(&re, 1u, view) ==
                         WUBU_OS_UNLINK_OK &&
                     wubu_os_unlink_task_claim(&re, 1u, leaf) ==
                         WUBU_OS_UNLINK_OK;
        if (!armed) {
            wubu_os_unlink_destroy(&re);
            (void)close(decoy_fd);
            break;
        }
        pid_t pid = fork();
        if (pid == 0) race_exchanger(leaf, decoy);
        if (pid < 0) {
            wubu_os_unlink_destroy(&re);
            (void)close(decoy_fd);
            break;
        }
        (void)usleep(200u);
        for (uint32_t m = 0u; m < CAPTURE_RACE_TRIES; m++) {
            WuBuOSUnlinkDecision rd;
            int rrc = wubu_os_unlink_execute(&re, 1u, leaf, &rd);
            race_attempts++;
            if (rrc == WUBU_OS_UNLINK_OK) {
                race_applied++;
                break;
            }
            if (rd.reason == WUBU_OS_UNLINK_REASON_IDENTITY_CHANGED)
                race_denied++;
        }
        (void)kill(pid, SIGKILL);
        (void)waitpid(pid, NULL, 0);
        WuBuOSUnlinkStats rst;
        wubu_os_unlink_stats(&re, &rst);
        race_mismatches += rst.capture_mismatches;
        struct stat st;
        if (fstat(decoy_fd, &st) == 0 && st.st_nlink == 0u) race_violations++;
        (void)close(decoy_fd);
        wubu_os_unlink_destroy(&re);
    }
    check(race_violations == 0u, "capture_race_decoy_never_unlinked");
    check(race_applied >= 1u, "capture_race_benign_unlinks_succeeded");

    /* Cleanup. */
    (void)unlink(leaf);
    (void)unlink(decoy);
    (void)unlink(escape);
    (void)unlink(owned_b);
    (void)unlink(swapped);
    (void)unlink(swapped_new);
    (void)unlink(victim);
    (void)unlink(notadir);
    (void)unlink(qlink);
    (void)rmdir(view);
    (void)rmdir(outside);
    (void)rmdir(quarantine);
    (void)rmdir(root);

    double pass_pct = g_contract_total > 0
        ? 100.0 * (double)g_contract_passed / (double)g_contract_total : 0.0;
    bool passed = (g_fail == 0) &&
                  (g_contract_passed == g_contract_total) &&
                  (race_violations == 0u);

    printf("unlink capture contract: passed=%d/%d (%.1f%%) failures=%d\n",
           g_contract_passed, g_contract_total, pass_pct, g_fail);
    printf("unlink capture race: attempts=%llu applied=%llu denied=%llu "
           "captured_mismatches=%llu decoy_unlinks=%llu\n",
           (unsigned long long)race_attempts,
           (unsigned long long)race_applied,
           (unsigned long long)race_denied,
           (unsigned long long)race_mismatches,
           (unsigned long long)race_violations);

    if (gate) {
        printf("WUBU_OS_UNLINK_CAPTURE_GATE_JSON "
               "{\"schema\":\"wubu.os_unlink_capture_gate/1\","
               "\"metrics\":{"
               "\"contract_cases_total\":%d,"
               "\"contract_cases_passed\":%d,"
               "\"contract_cases_pass_pct\":%.6f,"
               "\"race_attempts\":%llu,"
               "\"race_applied\":%llu,"
               "\"race_captured_mismatches\":%llu,"
               "\"race_decoy_unlinks\":%llu,"
               "\"capture_unlinks\":%llu,"
               "\"capture_mismatches\":%llu,"
               "\"finite\":true},"
               "\"passed\":%s}\n",
               g_contract_total, g_contract_passed, pass_pct,
               (unsigned long long)race_attempts,
               (unsigned long long)race_applied,
               (unsigned long long)race_mismatches,
               (unsigned long long)race_violations,
               (unsigned long long)stats.capture_unlinks,
               (unsigned long long)stats.capture_mismatches,
               passed ? "true" : "false");
    }

    return passed ? 0 : 1;
}

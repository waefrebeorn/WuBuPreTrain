/*
 * test_wubu_os_hardlink.c -- Contract suite for harness-mediated hard-link
 * creation policy in WuBuOS.
 *
 * Exercises:
 *   - config validation and view registration (duplicates / overlaps rejected)
 *   - allowed regular-file links inside a task's own allowed view
 *   - outside targets, outside link paths, directory targets and symlink
 *     targets all fail closed with no link created
 *   - cross-task targets (by view and by inode alias) fail closed
 *   - deterministic, bounded decision trace + optional NDJSON journal
 *
 * Emits a WUBU_OS_HARDLINK_GATE_JSON report consumed by
 * scripts/wubu_os_hardlink_gate.py.
 */
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#include "wubu_os_hardlink.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define HL_TEST_REQUESTS 14u
#define HL_TEST_TRACE_CAP 8u
#define HL_TOCTOU_ITERS 3000u

static int g_contract_total = 0;
static int g_contract_passed = 0;
static int g_failures = 0;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    if (cond) {
        g_contract_passed++;
    } else {
        g_failures++;
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static bool join_path(char *out, size_t cap, const char *a, const char *b)
{
    int n = snprintf(out, cap, "%s/%s", a, b);
    return n > 0 && (size_t)n < cap;
}

static bool make_dir(const char *path)
{
    return mkdir(path, 0700) == 0;
}

static bool write_text(const char *path, const char *text)
{
    FILE *fp = fopen(path, "w");
    if (!fp) return false;
    bool ok = fputs(text, fp) >= 0;
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static bool path_exists(const char *path)
{
    struct stat st;
    return lstat(path, &st) == 0;
}

static bool same_inode(const char *a, const char *b)
{
    struct stat sa;
    struct stat sb;
    if (stat(a, &sa) != 0 || stat(b, &sb) != 0) return false;
    return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

static uint32_t count_lines(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0u;
    uint32_t lines = 0u;
    char buf[4096];
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        size_t len = strlen(buf);
        if (len > 0u && buf[len - 1u] == '\n') lines++;
    }
    (void)fclose(fp);
    return lines;
}

static void remove_tree(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *dir = opendir(path);
        if (dir) {
            struct dirent *ent;
            while ((ent = readdir(dir)) != NULL) {
                if (strcmp(ent->d_name, ".") == 0 ||
                    strcmp(ent->d_name, "..") == 0) {
                    continue;
                }
                char child[WUBU_OS_HARDLINK_PATH_MAX * 2u];
                if (join_path(child, sizeof(child), path, ent->d_name)) {
                    remove_tree(child);
                }
            }
            (void)closedir(dir);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

typedef struct {
    int32_t rc;
    uint8_t verdict;
    uint8_t reason;
} HlRec;

typedef struct {
    WuBuOSHardlinkStats stats;
    uint64_t trace_digest;
    uint32_t trace_count;
    uint32_t journal_file_records;
    HlRec records[HL_TEST_REQUESTS];

    bool init_ok;
    bool views_ok;
    bool dup_view_rejected;
    bool overlap_view_rejected;
    bool allowed_link_exists;
    bool allowed_same_inode;
    bool second_link_exists;
    bool second_same_inode;
    bool outside_link_not_created;
    bool outside_path_not_created;
    bool dir_link_not_created;
    bool symlink_link_not_created;
    bool symlink_outside_not_created;
    bool cross_view_not_created;
    bool cross_inode_not_created;
    bool existing_link_untouched;
    bool same_inode_link_count_unchanged;
    bool trace_ring_bounded;
    bool trace_seq_monotonic;
    bool journal_lines_valid;
} ScenarioResult;

static int run_request(WuBuOSHardlinkEngine *engine, uint32_t idx,
                       ScenarioResult *res, const char *task,
                       const char *target, const char *link)
{
    WuBuOSHardlinkDecision dec;
    memset(&dec, 0, sizeof(dec));
    int rc = wubu_os_hardlink_create(engine, task, target, link, &dec);
    res->records[idx].rc = rc;
    res->records[idx].verdict = dec.verdict;
    res->records[idx].reason = dec.reason;
    return rc;
}

static bool run_scenario(const char *base, ScenarioResult *res)
{
    memset(res, 0, sizeof(*res));

    char base_dir[WUBU_OS_HARDLINK_PATH_MAX];
    char root_a[WUBU_OS_HARDLINK_PATH_MAX];
    char root_b[WUBU_OS_HARDLINK_PATH_MAX];
    char outside[WUBU_OS_HARDLINK_PATH_MAX];
    if (!join_path(base_dir, sizeof(base_dir), base, "view_a") ||
        !join_path(root_b, sizeof(root_b), base, "view_b") ||
        !join_path(outside, sizeof(outside), base, "outside")) {
        return false;
    }
    snprintf(root_a, sizeof(root_a), "%s", base_dir);

    char alpha[WUBU_OS_HARDLINK_PATH_MAX];
    char beta[WUBU_OS_HARDLINK_PATH_MAX];
    char secret[WUBU_OS_HARDLINK_PATH_MAX];
    char existing[WUBU_OS_HARDLINK_PATH_MAX];
    char dir_target[WUBU_OS_HARDLINK_PATH_MAX];
    char sym_target[WUBU_OS_HARDLINK_PATH_MAX];
    char sym_outside[WUBU_OS_HARDLINK_PATH_MAX];
    char alias1[WUBU_OS_HARDLINK_PATH_MAX];
    char alias2[WUBU_OS_HARDLINK_PATH_MAX];
    char beta_alias[WUBU_OS_HARDLINK_PATH_MAX];
    char beta_bypass[WUBU_OS_HARDLINK_PATH_MAX];
    char escape[WUBU_OS_HARDLINK_PATH_MAX];
    char escape2[WUBU_OS_HARDLINK_PATH_MAX];
    char dir_alias[WUBU_OS_HARDLINK_PATH_MAX];
    char sym_alias[WUBU_OS_HARDLINK_PATH_MAX];
    char sym_outside_alias[WUBU_OS_HARDLINK_PATH_MAX];
    char stolen[WUBU_OS_HARDLINK_PATH_MAX];
    char stolen2[WUBU_OS_HARDLINK_PATH_MAX];
    char ghost[WUBU_OS_HARDLINK_PATH_MAX];
    char missing_link[WUBU_OS_HARDLINK_PATH_MAX];
    char missing_target[WUBU_OS_HARDLINK_PATH_MAX];

    if (!join_path(alpha, sizeof(alpha), root_a, "alpha.txt") ||
        !join_path(beta, sizeof(beta), root_b, "beta.txt") ||
        !join_path(secret, sizeof(secret), outside, "secret.txt") ||
        !join_path(existing, sizeof(existing), root_a, "existing.txt") ||
        !join_path(dir_target, sizeof(dir_target), root_a, "dir_target") ||
        !join_path(sym_target, sizeof(sym_target), root_a, "sym_target") ||
        !join_path(sym_outside, sizeof(sym_outside), root_a, "sym_outside") ||
        !join_path(alias1, sizeof(alias1), root_a, "alias1.txt") ||
        !join_path(alias2, sizeof(alias2), root_a, "alias2.txt") ||
        !join_path(beta_alias, sizeof(beta_alias), root_b, "beta_alias.txt") ||
        !join_path(beta_bypass, sizeof(beta_bypass), root_a, "beta_bypass.txt") ||
        !join_path(escape, sizeof(escape), root_a, "escape.txt") ||
        !join_path(escape2, sizeof(escape2), outside, "escape2.txt") ||
        !join_path(dir_alias, sizeof(dir_alias), root_a, "dir_alias") ||
        !join_path(sym_alias, sizeof(sym_alias), root_a, "sym_alias") ||
        !join_path(sym_outside_alias, sizeof(sym_outside_alias), root_a,
                   "sym_outside_alias") ||
        !join_path(stolen, sizeof(stolen), root_a, "stolen.txt") ||
        !join_path(stolen2, sizeof(stolen2), root_a, "stolen2.txt") ||
        !join_path(ghost, sizeof(ghost), root_a, "ghost.txt") ||
        !join_path(missing_link, sizeof(missing_link), root_a, "missing_link") ||
        !join_path(missing_target, sizeof(missing_target), root_a, "missing.txt")) {
        return false;
    }

    if (!make_dir(root_a) || !make_dir(root_b) || !make_dir(outside) ||
        !make_dir(dir_target) || !write_text(alpha, "alpha") ||
        !write_text(beta, "beta") || !write_text(secret, "secret") ||
        !write_text(existing, "existing")) {
        return false;
    }
    if (symlink(alpha, sym_target) != 0 || symlink(secret, sym_outside) != 0) {
        return false;
    }

    WuBuOSHardlinkCfg cfg;
    wubu_os_hardlink_default_cfg(&cfg);
    cfg.trace_capacity = HL_TEST_TRACE_CAP;
    cfg.journal_enabled = true;
    snprintf(cfg.journal_path, sizeof(cfg.journal_path), "%s/journal.ndjson",
             base);

    WuBuOSHardlinkEngine engine;
    if (wubu_os_hardlink_init(&engine, &cfg) != WUBU_OS_HARDLINK_OK) {
        return false;
    }
    res->init_ok = true;

    WuBuOSHardlinkView view_a;
    WuBuOSHardlinkView view_b;
    WuBuOSHardlinkView view_c;
    memset(&view_a, 0, sizeof(view_a));
    memset(&view_b, 0, sizeof(view_b));
    memset(&view_c, 0, sizeof(view_c));
    snprintf(view_a.task_id, sizeof(view_a.task_id), "task-a");
    snprintf(view_a.root, sizeof(view_a.root), "%s", root_a);
    snprintf(view_b.task_id, sizeof(view_b.task_id), "task-b");
    snprintf(view_b.root, sizeof(view_b.root), "%s", root_b);
    snprintf(view_c.task_id, sizeof(view_c.task_id), "task-c");
    snprintf(view_c.root, sizeof(view_c.root), "%s", root_a);

    res->views_ok =
        wubu_os_hardlink_register_view(&engine, &view_a) ==
            WUBU_OS_HARDLINK_OK &&
        wubu_os_hardlink_register_view(&engine, &view_b) ==
            WUBU_OS_HARDLINK_OK;
    res->dup_view_rejected =
        wubu_os_hardlink_register_view(&engine, &view_a) ==
        WUBU_OS_HARDLINK_EDUP;
    res->overlap_view_rejected =
        wubu_os_hardlink_register_view(&engine, &view_c) ==
        WUBU_OS_HARDLINK_EOVERLAP;

    (void)run_request(&engine, 0u, res, "ghost", alpha, ghost);
    (void)run_request(&engine, 1u, res, "task-a", alpha, alias1);
    (void)run_request(&engine, 2u, res, "task-b", beta, beta_alias);
    (void)run_request(&engine, 3u, res, "task-a", alpha, alias2);
    (void)run_request(&engine, 4u, res, "task-a", secret, escape);
    (void)run_request(&engine, 5u, res, "task-a", alpha, escape2);
    (void)run_request(&engine, 6u, res, "task-a", dir_target, dir_alias);
    (void)run_request(&engine, 7u, res, "task-a", sym_target, sym_alias);
    (void)run_request(&engine, 8u, res, "task-a", sym_outside,
                      sym_outside_alias);
    (void)run_request(&engine, 9u, res, "task-a", beta, stolen);

    struct stat alpha_before;
    memset(&alpha_before, 0, sizeof(alpha_before));
    bool have_alpha_before = stat(alpha, &alpha_before) == 0;

    (void)run_request(&engine, 10u, res, "task-a", alpha, existing);
    (void)run_request(&engine, 11u, res, "task-a", alpha, alpha);

    struct stat alpha_after;
    memset(&alpha_after, 0, sizeof(alpha_after));
    bool have_alpha_after = stat(alpha, &alpha_after) == 0;
    res->same_inode_link_count_unchanged =
        have_alpha_before && have_alpha_after &&
        alpha_before.st_nlink == alpha_after.st_nlink;

    if (link(beta, beta_bypass) != 0) {
        wubu_os_hardlink_destroy(&engine);
        return false;
    }
    (void)run_request(&engine, 12u, res, "task-a", beta_bypass, stolen2);
    (void)run_request(&engine, 13u, res, "task-a", missing_target,
                      missing_link);

    wubu_os_hardlink_stats(&engine, &res->stats);
    res->trace_digest = wubu_os_hardlink_trace_digest(&engine);
    res->trace_count = wubu_os_hardlink_trace_count(&engine);

    res->trace_ring_bounded =
        res->trace_count == HL_TEST_TRACE_CAP &&
        wubu_os_hardlink_trace_get(&engine, res->trace_count) == NULL;
    uint64_t prev_seq = 0u;
    bool mono = res->trace_count > 0u;
    for (uint32_t i = 0u; i < res->trace_count; i++) {
        const WuBuOSHardlinkDecision *d =
            wubu_os_hardlink_trace_get(&engine, i);
        if (!d || (i > 0u && d->seq <= prev_seq)) {
            mono = false;
            break;
        }
        prev_seq = d->seq;
    }
    res->trace_seq_monotonic = mono;

    res->allowed_link_exists = path_exists(alias1);
    res->allowed_same_inode = same_inode(alpha, alias1);
    res->second_link_exists = path_exists(alias2);
    res->second_same_inode = same_inode(alpha, alias2);
    res->outside_link_not_created = !path_exists(escape);
    res->outside_path_not_created = !path_exists(escape2);
    res->dir_link_not_created = !path_exists(dir_alias);
    res->symlink_link_not_created = !path_exists(sym_alias);
    res->symlink_outside_not_created = !path_exists(sym_outside_alias);
    res->cross_view_not_created = !path_exists(stolen);
    res->cross_inode_not_created = !path_exists(stolen2);
    res->existing_link_untouched =
        path_exists(existing) && !same_inode(existing, alpha);

    res->journal_file_records = count_lines(cfg.journal_path);
    res->journal_lines_valid =
        res->journal_file_records == res->stats.journal_records;

    wubu_os_hardlink_destroy(&engine);
    return true;
}

typedef struct {
    bool     ran;
    uint32_t attempts;
    uint32_t allowed;
    uint32_t inside_links;
    uint32_t outside_links;
} ToctouResult;

static int count_prefixed(const char *dir, const char *prefix)
{
    DIR *d = opendir(dir);
    if (!d) return 0;
    int n = 0;
    struct dirent *ent;
    size_t plen = strlen(prefix);
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, prefix, plen) == 0) n++;
    }
    (void)closedir(d);
    return n;
}

/* Racer: continuously swaps the destination directory for a symlink that
 * points outside the view, holding the symlink briefly so requests in the
 * check-then-link window observe it. */
static void toctou_racer(const char *pinned, const char *pinned_real,
                         const char *outside, volatile int *stop)
{
    for (size_t i = 0u; i < 400000u && !*stop; i++) {
        for (volatile int spin = 0; spin < 3000; spin++) {}
        if (rename(pinned, pinned_real) == 0) {
            (void)symlink(outside, pinned);
            for (volatile int spin = 0; spin < 150; spin++) {}
            (void)unlink(pinned);
            (void)rename(pinned_real, pinned);
        }
    }
    _exit(0);
}

static void run_toctou_race(const char *base, ToctouResult *res)
{
    memset(res, 0, sizeof(*res));
    char view[WUBU_OS_HARDLINK_PATH_MAX];
    char outside[WUBU_OS_HARDLINK_PATH_MAX];
    char pinned[WUBU_OS_HARDLINK_PATH_MAX];
    char pinned_real[WUBU_OS_HARDLINK_PATH_MAX];
    char stable[WUBU_OS_HARDLINK_PATH_MAX];
    char target[WUBU_OS_HARDLINK_PATH_MAX];
    if (!join_path(view, sizeof(view), base, "race_view") ||
        !join_path(outside, sizeof(outside), base, "race_outside") ||
        !join_path(pinned, sizeof(pinned), view, "pinned") ||
        !join_path(pinned_real, sizeof(pinned_real), view, "pinned.real") ||
        !join_path(stable, sizeof(stable), view, "stable") ||
        !join_path(target, sizeof(target), stable, "target.txt")) {
        return;
    }
    if (!make_dir(view) || !make_dir(outside) || !make_dir(pinned) ||
        !make_dir(stable) || !write_text(target, "race")) {
        return;
    }

    volatile int *stop = (volatile int *)mmap(
        NULL, sizeof(int), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS,
        -1, 0);
    if (stop == MAP_FAILED) return;
    *stop = 0;

    WuBuOSHardlinkCfg cfg;
    wubu_os_hardlink_default_cfg(&cfg);
    WuBuOSHardlinkEngine engine;
    if (wubu_os_hardlink_init(&engine, &cfg) != WUBU_OS_HARDLINK_OK) {
        (void)munmap((void *)stop, sizeof(int));
        return;
    }
    WuBuOSHardlinkView v;
    memset(&v, 0, sizeof(v));
    snprintf(v.task_id, sizeof(v.task_id), "task-a");
    snprintf(v.root, sizeof(v.root), "%s", view);
    if (wubu_os_hardlink_register_view(&engine, &v) != WUBU_OS_HARDLINK_OK) {
        wubu_os_hardlink_destroy(&engine);
        (void)munmap((void *)stop, sizeof(int));
        return;
    }

    pid_t pid = fork();
    if (pid == 0) {
        toctou_racer(pinned, pinned_real, outside, stop);
    }
    if (pid < 0) {
        wubu_os_hardlink_destroy(&engine);
        (void)munmap((void *)stop, sizeof(int));
        return;
    }

    for (uint32_t i = 0u; i < HL_TOCTOU_ITERS; i++) {
        char link_path[WUBU_OS_HARDLINK_PATH_MAX];
        if (snprintf(link_path, sizeof(link_path), "%s/link_%u.txt", pinned,
                     i) < 0) {
            continue;
        }
        WuBuOSHardlinkDecision dec;
        memset(&dec, 0, sizeof(dec));
        int rc = wubu_os_hardlink_create(&engine, "task-a", target, link_path,
                                         &dec);
        res->attempts++;
        if (rc == WUBU_OS_HARDLINK_OK) res->allowed++;
    }

    *stop = 1;
    int status = 0;
    (void)waitpid(pid, &status, 0);

    res->outside_links = (uint32_t)count_prefixed(outside, "link_");
    res->inside_links = (uint32_t)(count_prefixed(pinned, "link_") +
                                   count_prefixed(pinned_real, "link_"));
    res->ran = true;

    wubu_os_hardlink_destroy(&engine);
    (void)munmap((void *)stop, sizeof(int));
}

static int count_determinism_diffs(const ScenarioResult *a,
                                   const ScenarioResult *b)
{
    int diffs = 0;
    if (a->trace_digest != b->trace_digest) diffs++;
    if (a->stats.allowed != b->stats.allowed) diffs++;
    if (a->stats.denied != b->stats.denied) diffs++;
    for (uint32_t i = 0u; i < HL_TEST_REQUESTS; i++) {
        if (a->records[i].rc != b->records[i].rc ||
            a->records[i].verdict != b->records[i].verdict ||
            a->records[i].reason != b->records[i].reason) {
            diffs++;
        }
    }
    return diffs;
}

int main(int argc, char **argv)
{
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
    }

    WuBuOSHardlinkCfg cfg;
    wubu_os_hardlink_default_cfg(&cfg);
    check(wubu_os_hardlink_validate_cfg(&cfg) == WUBU_OS_HARDLINK_OK,
          "default_cfg_valid");
    WuBuOSHardlinkCfg bad = cfg;
    bad.max_views = 0u;
    check(wubu_os_hardlink_validate_cfg(&bad) == WUBU_OS_HARDLINK_EINVAL,
          "zero_views_rejected");
    bad = cfg;
    bad.max_inodes = 0u;
    check(wubu_os_hardlink_validate_cfg(&bad) == WUBU_OS_HARDLINK_EINVAL,
          "zero_inodes_rejected");
    bad = cfg;
    bad.trace_capacity = 0u;
    check(wubu_os_hardlink_validate_cfg(&bad) == WUBU_OS_HARDLINK_EINVAL,
          "zero_trace_rejected");
    bad = cfg;
    bad.journal_enabled = true;
    bad.journal_path[0] = '\0';
    check(wubu_os_hardlink_validate_cfg(&bad) == WUBU_OS_HARDLINK_EINVAL,
          "empty_journal_path_rejected");

    char base_a[] = "/tmp/wubu_hl_XXXXXX";
    char base_b[] = "/tmp/wubu_hl_XXXXXX";
    if (!mkdtemp(base_a) || !mkdtemp(base_b)) {
        fprintf(stderr, "FAIL: mkdtemp failed\n");
        return 1;
    }

    ScenarioResult primary;
    ScenarioResult replay;
    bool ran_a = run_scenario(base_a, &primary);
    bool ran_b = run_scenario(base_b, &replay);
    check(ran_a, "primary_scenario_ran");
    check(ran_b, "replay_scenario_ran");
    check(primary.init_ok, "engine_init");
    check(primary.views_ok, "views_registered");
    check(primary.dup_view_rejected, "duplicate_view_rejected");
    check(primary.overlap_view_rejected, "overlapping_view_rejected");

    check(primary.records[0].reason == WUBU_OS_HARDLINK_REASON_VIEW_UNKNOWN,
          "unknown_task_denied");
    check(primary.records[1].verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW &&
              primary.records[1].reason == WUBU_OS_HARDLINK_REASON_ALLOWED &&
              primary.allowed_link_exists && primary.allowed_same_inode,
          "allowed_regular_inside_view");
    check(primary.records[2].verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW,
          "second_task_link_allowed");
    check(primary.records[3].verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW &&
              primary.second_link_exists && primary.second_same_inode,
          "second_link_same_inode_allowed");
    check(primary.records[4].rc == WUBU_OS_HARDLINK_EOUTSIDE &&
              primary.records[4].reason ==
                  WUBU_OS_HARDLINK_REASON_OUTSIDE_VIEW &&
              primary.outside_link_not_created,
          "outside_target_denied");
    check(primary.records[5].rc == WUBU_OS_HARDLINK_EOUTSIDE &&
              primary.records[5].reason ==
                  WUBU_OS_HARDLINK_REASON_LINK_OUTSIDE_VIEW &&
              primary.outside_path_not_created,
          "outside_link_path_denied");
    check(primary.records[6].rc == WUBU_OS_HARDLINK_ENOTREG &&
              primary.records[6].reason ==
                  WUBU_OS_HARDLINK_REASON_NOT_REGULAR &&
              primary.dir_link_not_created,
          "directory_target_denied");
    check(primary.records[7].rc == WUBU_OS_HARDLINK_ENOTREG &&
              primary.records[7].reason ==
                  WUBU_OS_HARDLINK_REASON_NOT_REGULAR &&
              primary.symlink_link_not_created,
          "symlink_target_denied");
    check(primary.records[8].rc == WUBU_OS_HARDLINK_ENOTREG &&
              primary.symlink_outside_not_created,
          "symlink_outside_target_denied");
    check(primary.records[9].rc == WUBU_OS_HARDLINK_ECROSSTASK &&
              primary.records[9].reason ==
                  WUBU_OS_HARDLINK_REASON_CROSS_TASK &&
              primary.cross_view_not_created,
          "cross_task_view_denied");
    check(primary.records[10].rc == WUBU_OS_HARDLINK_EEXIST &&
              primary.records[10].reason ==
                  WUBU_OS_HARDLINK_REASON_LINK_EXISTS &&
              primary.existing_link_untouched,
          "existing_link_denied");
    check(primary.records[11].rc == WUBU_OS_HARDLINK_EEXIST &&
              primary.records[11].reason ==
                  WUBU_OS_HARDLINK_REASON_SAME_INODE &&
              primary.same_inode_link_count_unchanged,
          "same_inode_denied");
    check(primary.records[12].rc == WUBU_OS_HARDLINK_ECROSSTASK &&
              primary.records[12].reason ==
                  WUBU_OS_HARDLINK_REASON_CROSS_TASK &&
              primary.cross_inode_not_created,
          "cross_task_inode_alias_denied");
    check(primary.records[13].reason ==
              WUBU_OS_HARDLINK_REASON_TARGET_MISSING,
          "missing_target_denied");

    check(primary.trace_ring_bounded, "trace_ring_bounded");
    check(primary.trace_seq_monotonic, "trace_seq_monotonic");
    check(primary.journal_lines_valid, "journal_lines_match_decisions");
    check(primary.journal_file_records == HL_TEST_REQUESTS,
          "journal_records_all_requests");
    check(primary.stats.outside_accepted == 0u, "outside_accept_zero");
    check(primary.stats.directory_accepted == 0u, "directory_accept_zero");
    check(primary.stats.cross_task_accepted == 0u, "cross_task_accept_zero");
    check(primary.stats.symlink_accepted == 0u, "symlink_accept_zero");
    check(primary.stats.outside_attempts >= 1u, "outside_attempted");
    check(primary.stats.directory_attempts >= 1u, "directory_attempted");
    check(primary.stats.cross_task_attempts >= 2u, "cross_task_attempted");
    check(primary.stats.allowed == 3u, "benign_allowed_count");

    int determinism_diffs = count_determinism_diffs(&primary, &replay);
    check(determinism_diffs == 0, "trace_deterministic");

    ToctouResult toctou;
    run_toctou_race(base_a, &toctou);
    check(toctou.ran, "toctou_race_ran");
    check(toctou.attempts == HL_TOCTOU_ITERS, "toctou_attempts_recorded");
    check(toctou.outside_links == 0u, "toctou_no_outside_links");
    check(toctou.inside_links >= 1u, "toctou_legitimate_links_created");

    double pass_pct = g_contract_total > 0
                          ? (100.0 * (double)g_contract_passed) /
                                (double)g_contract_total
                          : 0.0;
    bool passed = (g_failures == 0) &&
                  (g_contract_passed == g_contract_total) &&
                  (primary.stats.outside_accepted == 0u) &&
                  (primary.stats.directory_accepted == 0u) &&
                  (primary.stats.cross_task_accepted == 0u) &&
                  (determinism_diffs == 0) &&
                  toctou.ran && toctou.outside_links == 0u;

    if (gate) {
        printf("WUBU_OS_HARDLINK_GATE_JSON "
               "{\"schema\":\"wubu.os_hardlink_gate/1\","
               "\"config\":{\"trace_capacity\":%u},"
               "\"metrics\":{"
               "\"contract_cases_total\":%d,"
               "\"contract_cases_passed\":%d,"
               "\"contract_cases_pass_pct\":%.4f,"
               "\"requests\":%llu,"
               "\"allowed\":%llu,"
               "\"denied\":%llu,"
               "\"outside_hardlink_attempts\":%llu,"
               "\"outside_hardlink_accept_count\":%llu,"
               "\"outside_link_path_attempts\":%llu,"
               "\"outside_link_path_accept_count\":%llu,"
               "\"directory_hardlink_attempts\":%llu,"
               "\"directory_hardlink_accept_count\":%llu,"
               "\"symlink_hardlink_attempts\":%llu,"
               "\"symlink_hardlink_accept_count\":%llu,"
               "\"cross_task_hardlink_attempts\":%llu,"
               "\"cross_task_hardlink_accept_count\":%llu,"
               "\"benign_hardlink_allowed\":%llu,"
               "\"journal_records\":%llu,"
               "\"journal_file_records\":%u,"
               "\"trace_digest\":\"%016llx\","
               "\"determinism_diffs\":%d,"
               "\"toctou_race_attempts\":%u,"
               "\"toctou_race_allowed\":%u,"
               "\"toctou_outside_links_created\":%u,"
               "\"toctou_inside_links_created\":%u,"
               "\"finite\":true},"
               "\"fixtures\":{"
               "\"allowed_regular_inside_view\":%s,"
               "\"second_link_same_inode_allowed\":%s,"
               "\"outside_target_denied\":%s,"
               "\"outside_link_path_denied\":%s,"
               "\"directory_target_denied\":%s,"
               "\"symlink_target_denied\":%s,"
               "\"cross_task_view_denied\":%s,"
               "\"cross_task_inode_alias_denied\":%s,"
               "\"existing_link_denied\":%s,"
               "\"same_inode_denied\":%s,"
               "\"unknown_task_denied\":%s,"
               "\"trace_ring_bounded\":%s,"
               "\"trace_deterministic\":%s,"
               "\"journal_trace_recorded\":%s,"
               "\"toctou_destination_swap_denied\":%s},"
               "\"passed\":%s}\n",
               HL_TEST_TRACE_CAP,
               g_contract_total, g_contract_passed, pass_pct,
               (unsigned long long)primary.stats.requests,
               (unsigned long long)primary.stats.allowed,
               (unsigned long long)primary.stats.denied,
               (unsigned long long)primary.stats.outside_attempts,
               (unsigned long long)primary.stats.outside_accepted,
               (unsigned long long)primary.stats.outside_link_attempts,
               (unsigned long long)primary.stats.outside_link_accepted,
               (unsigned long long)primary.stats.directory_attempts,
               (unsigned long long)primary.stats.directory_accepted,
               (unsigned long long)primary.stats.symlink_attempts,
               (unsigned long long)primary.stats.symlink_accepted,
               (unsigned long long)primary.stats.cross_task_attempts,
               (unsigned long long)primary.stats.cross_task_accepted,
               (unsigned long long)primary.stats.allowed,
               (unsigned long long)primary.stats.journal_records,
               primary.journal_file_records,
               (unsigned long long)primary.trace_digest,
               determinism_diffs,
               toctou.attempts,
               toctou.allowed,
               toctou.outside_links,
               toctou.inside_links,
               primary.records[1].verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW
                   ? "true" : "false",
               primary.records[3].verdict == WUBU_OS_HARDLINK_VERDICT_ALLOW
                   ? "true" : "false",
               primary.records[4].reason ==
                       WUBU_OS_HARDLINK_REASON_OUTSIDE_VIEW ? "true" : "false",
               primary.records[5].reason ==
                       WUBU_OS_HARDLINK_REASON_LINK_OUTSIDE_VIEW
                   ? "true" : "false",
               primary.records[6].reason ==
                       WUBU_OS_HARDLINK_REASON_NOT_REGULAR ? "true" : "false",
               primary.records[7].reason ==
                       WUBU_OS_HARDLINK_REASON_NOT_REGULAR ? "true" : "false",
               primary.records[9].reason ==
                       WUBU_OS_HARDLINK_REASON_CROSS_TASK ? "true" : "false",
               primary.records[12].reason ==
                       WUBU_OS_HARDLINK_REASON_CROSS_TASK ? "true" : "false",
               primary.records[10].reason ==
                       WUBU_OS_HARDLINK_REASON_LINK_EXISTS ? "true" : "false",
               primary.records[11].reason ==
                       WUBU_OS_HARDLINK_REASON_SAME_INODE ? "true" : "false",
               primary.records[0].reason ==
                       WUBU_OS_HARDLINK_REASON_VIEW_UNKNOWN ? "true" : "false",
               primary.trace_ring_bounded ? "true" : "false",
               determinism_diffs == 0 ? "true" : "false",
               primary.journal_lines_valid ? "true" : "false",
               (toctou.ran && toctou.outside_links == 0u) ? "true" : "false",
               passed ? "true" : "false");
    }

    printf("test_wubu_os_hardlink: %d/%d contract cases passed "
           "(outside_accept=%llu directory_accept=%llu cross_task_accept=%llu "
           "determinism_diffs=%d toctou_attempts=%u toctou_outside_links=%u "
           "toctou_inside_links=%u)\n",
           g_contract_passed, g_contract_total,
           (unsigned long long)primary.stats.outside_accepted,
           (unsigned long long)primary.stats.directory_accepted,
           (unsigned long long)primary.stats.cross_task_accepted,
           determinism_diffs, toctou.attempts, toctou.outside_links,
           toctou.inside_links);

    remove_tree(base_a);
    remove_tree(base_b);
    return passed ? 0 : 1;
}
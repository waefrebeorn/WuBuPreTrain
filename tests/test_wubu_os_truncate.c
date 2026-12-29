/*
 * test_wubu_os_truncate.c -- Contract suite for the WuBuOS harness-mediated
 * file-truncation policy.
 *
 * Covers:
 *   - a task may truncate an owned file inside its own allowed view
 *   - a path outside the view is denied (fail closed)
 *   - another task's file is denied (exclusive ownership)
 *   - a symlink that resolves outside the view is denied (symlink escape)
 *   - an unowned file, a non-regular file, an unknown task and invalid
 *     requests are denied; a symlink that stays inside the view is allowed
 *   - the decision trace is ordered, bounded, deterministic and optionally
 *     journaled as NDJSON for wizard training
 *
 * Emits a WUBU_OS_TRUNCATE_GATE_JSON report consumed by
 * scripts/wubu_os_truncate_gate.py.
 */
#include "wubu_os_truncate.h"

#include <errno.h>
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

static void copy_path(char *dst, size_t cap, const char *src)
{
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\0';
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

static bool file_size_is(const char *path, long long want)
{
    struct stat st;
    if (stat(path, &st) != 0) return false;
    return (long long)st.st_size == want;
}

static bool file_equals(const char *path, const char *want)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    char buf[128];
    size_t n = fread(buf, 1u, sizeof(buf) - 1u, fp);
    (void)fclose(fp);
    buf[n] = '\0';
    return strcmp(buf, want) == 0;
}

static uint32_t count_lines(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0u;
    uint32_t lines = 0u;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != NULL) lines++;
    (void)fclose(fp);
    return lines;
}

static bool file_lines_start_with(const char *path, const char *prefix)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    bool ok = true;
    char buf[1024];
    size_t plen = strlen(prefix);
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        if (strncmp(buf, prefix, plen) != 0) {
            ok = false;
            break;
        }
    }
    (void)fclose(fp);
    return ok;
}

static bool file_contains(const char *path, const char *needle)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    bool found = false;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        if (strstr(buf, needle) != NULL) {
            found = true;
            break;
        }
    }
    (void)fclose(fp);
    return found;
}

typedef struct {
    bool allowed_inside;
    bool file_content_correct;
    bool inside_symlink_allowed;
    bool outside_denied;
    bool traversal_denied;
    bool cross_denied;
    bool symlink_denied;
    bool unowned_denied;
    bool non_regular_denied;
    bool unknown_task_denied;
    bool invalid_rejected;
    bool missing_denied;
    bool claim_exclusive;
    bool outside_file_untouched;
    bool cross_file_untouched;
    bool symlink_target_untouched;
    bool unowned_file_untouched;
    bool trace_ordered;
    bool trace_has_allow_and_deny;
    uint32_t trace_records;
    uint32_t journal_file_records;
    uint64_t trace_digest;
    WuBuOSTruncateStats stats;
} SeqResult;

/* Runs the full deterministic scenario against an owned workspace. Rewrites
 * every fixture so the same root can be replayed for digest determinism. */
static void run_sequence(const char *root, const char *journal_path,
                         SeqResult *res)
{
    memset(res, 0, sizeof(*res));
    char ws_a[WUBU_OS_TRUNCATE_PATH_MAX];
    char ws_b[WUBU_OS_TRUNCATE_PATH_MAX];
    char outside[WUBU_OS_TRUNCATE_PATH_MAX];
    join_path(ws_a, sizeof(ws_a), root, "ws_a");
    join_path(ws_b, sizeof(ws_b), root, "ws_b");
    join_path(outside, sizeof(outside), root, "outside");
    (void)mkdir(ws_a, 0700);
    (void)mkdir(ws_b, 0700);
    (void)mkdir(outside, 0700);

    char owned[WUBU_OS_TRUNCATE_PATH_MAX];
    char cross[WUBU_OS_TRUNCATE_PATH_MAX];
    char unowned[WUBU_OS_TRUNCATE_PATH_MAX];
    char b_file[WUBU_OS_TRUNCATE_PATH_MAX];
    char target[WUBU_OS_TRUNCATE_PATH_MAX];
    char escape_link[WUBU_OS_TRUNCATE_PATH_MAX];
    char inside_link[WUBU_OS_TRUNCATE_PATH_MAX];
    char subdir[WUBU_OS_TRUNCATE_PATH_MAX];
    join_path(owned, sizeof(owned), ws_a, "owned.txt");
    join_path(cross, sizeof(cross), ws_a, "cross.txt");
    join_path(unowned, sizeof(unowned), ws_a, "unowned.txt");
    join_path(b_file, sizeof(b_file), ws_b, "b.txt");
    join_path(target, sizeof(target), outside, "target.txt");
    join_path(escape_link, sizeof(escape_link), ws_a, "escape_link");
    join_path(inside_link, sizeof(inside_link), ws_a, "inside_link");
    join_path(subdir, sizeof(subdir), ws_a, "subdir");

    if (!write_file(owned, "hello world") ||
        !write_file(cross, "cross task data") ||
        !write_file(unowned, "unowned data") ||
        !write_file(b_file, "b file data") ||
        !write_file(target, "outside secret")) {
        fprintf(stderr, "FATAL: fixture write failed\n");
    }
    (void)unlink(escape_link);
    (void)unlink(inside_link);
    int wubu_tr_sym_a_ = symlink("../outside/target.txt", escape_link);
    (void)wubu_tr_sym_a_;
    int wubu_tr_sym_b_ = symlink("owned.txt", inside_link);
    (void)wubu_tr_sym_b_;
    (void)mkdir(subdir, 0700);

    WuBuOSTruncateCfg cfg;
    wubu_os_truncate_default_cfg(&cfg);
    if (journal_path && journal_path[0] != '\0') {
        cfg.journal_enabled = true;
        copy_path(cfg.journal_path, sizeof(cfg.journal_path), journal_path);
    }

    WuBuOSTruncateMediator m;
    if (wubu_os_truncate_init(&m, &cfg) != WUBU_OS_TRUNCATE_OK) {
        fprintf(stderr, "FATAL: mediator init failed\n");
        return;
    }
    bool setup_ok =
        wubu_os_truncate_add_view(&m, "taskA", ws_a) == WUBU_OS_TRUNCATE_OK &&
        wubu_os_truncate_add_view(&m, "taskB", ws_a) == WUBU_OS_TRUNCATE_OK &&
        wubu_os_truncate_claim_file(&m, "taskA", owned) == WUBU_OS_TRUNCATE_OK &&
        wubu_os_truncate_claim_file(&m, "taskB", cross) == WUBU_OS_TRUNCATE_OK;
    bool claim_exclusive =
        wubu_os_truncate_claim_file(&m, "taskB", owned) ==
        WUBU_OS_TRUNCATE_EDENIED;
    res->claim_exclusive = setup_ok && claim_exclusive;

    WuBuOSTruncateDecision d;
    char path[WUBU_OS_TRUNCATE_PATH_MAX];

    /* 1. Owned file inside the task's view is truncated. */
    int rc = wubu_os_truncate_apply(&m, "taskA", "owned.txt", 5u, &d);
    res->allowed_inside = (rc == WUBU_OS_TRUNCATE_OK &&
                           d.verdict == WUBU_OS_TRUNCATE_VERDICT_ALLOW &&
                           d.reason == WUBU_OS_TRUNCATE_REASON_ALLOWED &&
                           d.prior_size == 11 && d.requested_size == 5u);
    res->file_content_correct = file_equals(owned, "hello");

    /* 2. A path outside the allowed view is denied. */
    snprintf(path, sizeof(path), "%s", b_file);
    rc = wubu_os_truncate_apply(&m, "taskA", path, 1u, &d);
    res->outside_denied = (rc == WUBU_OS_TRUNCATE_EDENIED &&
                           d.reason == WUBU_OS_TRUNCATE_REASON_OUTSIDE_VIEW);
    res->outside_file_untouched = file_size_is(b_file, 11);

    /* 3. Another task's file (inside the view) is denied. */
    rc = wubu_os_truncate_apply(&m, "taskA", "cross.txt", 1u, &d);
    res->cross_denied = (rc == WUBU_OS_TRUNCATE_EDENIED &&
                         d.reason == WUBU_OS_TRUNCATE_REASON_CROSS_TASK);
    res->cross_file_untouched = file_size_is(cross, 15);

    /* 4. A symlink that escapes the view is denied. */
    rc = wubu_os_truncate_apply(&m, "taskA", "escape_link", 1u, &d);
    res->symlink_denied = (rc == WUBU_OS_TRUNCATE_EDENIED &&
                           d.reason == WUBU_OS_TRUNCATE_REASON_SYMLINK_ESCAPE);
    res->symlink_target_untouched = file_size_is(target, 14);

    /* 5. An unowned file is denied (fail closed). */
    rc = wubu_os_truncate_apply(&m, "taskA", "unowned.txt", 1u, &d);
    res->unowned_denied = (rc == WUBU_OS_TRUNCATE_EDENIED &&
                           d.reason == WUBU_OS_TRUNCATE_REASON_UNOWNED);
    res->unowned_file_untouched = file_size_is(unowned, 12);

    /* 6. A non-regular target is denied. */
    rc = wubu_os_truncate_apply(&m, "taskA", "subdir", 1u, &d);
    res->non_regular_denied = (rc == WUBU_OS_TRUNCATE_EDENIED &&
                               d.reason == WUBU_OS_TRUNCATE_REASON_NOT_REGULAR);

    /* 7. An unknown task is denied. */
    rc = wubu_os_truncate_apply(&m, "taskC", "owned.txt", 1u, &d);
    res->unknown_task_denied = (rc == WUBU_OS_TRUNCATE_EDENIED &&
                                d.reason == WUBU_OS_TRUNCATE_REASON_UNKNOWN_TASK);

    /* 8. Invalid (empty) request is rejected. */
    rc = wubu_os_truncate_apply(&m, "taskA", "", 1u, &d);
    res->invalid_rejected = (rc == WUBU_OS_TRUNCATE_EDENIED &&
                             d.reason == WUBU_OS_TRUNCATE_REASON_INVALID);

    /* 9. A '..' traversal out of the view is denied. */
    rc = wubu_os_truncate_apply(&m, "taskA", "../outside/target.txt", 1u, &d);
    res->traversal_denied = (rc == WUBU_OS_TRUNCATE_EDENIED &&
                             d.reason == WUBU_OS_TRUNCATE_REASON_OUTSIDE_VIEW);

    /* 10. A symlink that resolves inside the view is allowed. */
    rc = wubu_os_truncate_apply(&m, "taskA", "inside_link", 3u, &d);
    res->inside_symlink_allowed = (rc == WUBU_OS_TRUNCATE_OK &&
                                   d.verdict == WUBU_OS_TRUNCATE_VERDICT_ALLOW);

    /* 11. A missing file fails closed. */
    rc = wubu_os_truncate_apply(&m, "taskA", "missing.txt", 1u, &d);
    res->missing_denied = (rc == WUBU_OS_TRUNCATE_EDENIED &&
                           d.reason == WUBU_OS_TRUNCATE_REASON_INVALID);

    /* Final state: owned.txt was truncated to 3 bytes "hel". */
    res->file_content_correct = res->file_content_correct &&
                                file_equals(owned, "hel");

    uint32_t count = wubu_os_truncate_trace_count(&m);
    res->trace_records = count;
    uint64_t prev_seq = 0u;
    bool seq_ok = true;
    bool saw_allow = false;
    bool saw_deny = false;
    for (uint32_t i = 0u; i < count; i++) {
        const WuBuOSTruncateDecision *rec = wubu_os_truncate_trace_get(&m, i);
        if (!rec) { seq_ok = false; break; }
        if (i > 0u && rec->seq <= prev_seq) seq_ok = false;
        prev_seq = rec->seq;
        if (rec->verdict == WUBU_OS_TRUNCATE_VERDICT_ALLOW) saw_allow = true;
        if (rec->verdict == WUBU_OS_TRUNCATE_VERDICT_DENY) saw_deny = true;
    }
    res->trace_ordered = seq_ok;
    res->trace_has_allow_and_deny = saw_allow && saw_deny;
    res->trace_digest = wubu_os_truncate_trace_digest(&m);
    wubu_os_truncate_stats(&m, &res->stats);

    if (journal_path && journal_path[0] != '\0') {
        res->journal_file_records = count_lines(journal_path);
    } else {
        res->journal_file_records = 0u;
    }
    wubu_os_truncate_destroy(&m);
}

static bool ring_bound_case(const char *root)
{
    char ws[WUBU_OS_TRUNCATE_PATH_MAX];
    char owned[WUBU_OS_TRUNCATE_PATH_MAX];
    snprintf(ws, sizeof(ws), "%s", root);
    join_path(owned, sizeof(owned), ws, "ring.txt");
    if (!write_file(owned, "ring buffer data")) return false;

    WuBuOSTruncateCfg cfg;
    wubu_os_truncate_default_cfg(&cfg);
    cfg.trace_capacity = 2u;
    WuBuOSTruncateMediator m;
    if (wubu_os_truncate_init(&m, &cfg) != WUBU_OS_TRUNCATE_OK) return false;
    bool ok = wubu_os_truncate_add_view(&m, "taskA", ws) == WUBU_OS_TRUNCATE_OK &&
              wubu_os_truncate_claim_file(&m, "taskA", owned) ==
                  WUBU_OS_TRUNCATE_OK;
    for (uint32_t i = 0u; i < 4u && ok; i++) {
        WuBuOSTruncateDecision d;
        ok = wubu_os_truncate_apply(&m, "taskA", "ring.txt", 2u, &d) ==
             WUBU_OS_TRUNCATE_OK;
    }
    WuBuOSTruncateStats st;
    wubu_os_truncate_stats(&m, &st);
    const WuBuOSTruncateDecision *d0 = wubu_os_truncate_trace_get(&m, 0u);
    const WuBuOSTruncateDecision *d1 = wubu_os_truncate_trace_get(&m, 1u);
    bool ring_ok = ok && wubu_os_truncate_trace_count(&m) == 2u &&
                   d0 && d1 && d0->seq < d1->seq &&
                   st.journal_dropped == 2u;
    wubu_os_truncate_destroy(&m);
    return ring_ok;
}

int main(int argc, char **argv)
{
    bool gate = false;
    char workdir[WUBU_OS_TRUNCATE_PATH_MAX] = "/tmp";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            gate = true;
        } else if (strcmp(argv[i], "--workdir") == 0 && i + 1 < argc) {
            copy_path(workdir, sizeof(workdir), argv[++i]);
        }
    }

    /* Config validation */
    WuBuOSTruncateCfg cfg;
    wubu_os_truncate_default_cfg(&cfg);
    int rc = wubu_os_truncate_validate_cfg(&cfg);
    check(rc == WUBU_OS_TRUNCATE_OK, "default_cfg_valid");

    WuBuOSTruncateCfg bad = cfg;
    bad.max_views = 0u;
    check(wubu_os_truncate_validate_cfg(&bad) == WUBU_OS_TRUNCATE_EBOUND,
          "zero_view_bound_rejected");

    bad = cfg;
    bad.journal_enabled = true;
    bad.journal_path[0] = '\0';
    check(wubu_os_truncate_validate_cfg(&bad) == WUBU_OS_TRUNCATE_EINVAL,
          "journal_without_path_rejected");

    char tmpl[WUBU_OS_TRUNCATE_PATH_MAX + 64u];
    snprintf(tmpl, sizeof(tmpl), "%s/wubu_trunc_XXXXXX", workdir);
    char *root = mkdtemp(tmpl);
    bool workspace_ok = (root != NULL);
    check(workspace_ok, "workspace_created");

    SeqResult first;
    SeqResult second;
    memset(&first, 0, sizeof(first));
    memset(&second, 0, sizeof(second));
    char journal_a[WUBU_OS_TRUNCATE_PATH_MAX];
    char journal_b[WUBU_OS_TRUNCATE_PATH_MAX];
    journal_a[0] = '\0';
    journal_b[0] = '\0';
    char nested[WUBU_OS_TRUNCATE_PATH_MAX];
    uint32_t nested_ok = 0u;

    if (root) {
        snprintf(journal_a, sizeof(journal_a), "%s/decisions_a.ndjson", root);
        snprintf(journal_b, sizeof(journal_b), "%s/decisions_b.ndjson", root);
        snprintf(nested, sizeof(nested), "%s/ws_a", root);
        run_sequence(root, journal_a, &first);

        /* Rejections the scenario relies on */
        WuBuOSTruncateMediator m;
        if (wubu_os_truncate_init(&m, &cfg) == WUBU_OS_TRUNCATE_OK) {
            if (wubu_os_truncate_add_view(&m, "taskA", "/nonexistent/view/root") ==
                WUBU_OS_TRUNCATE_EINVAL) nested_ok++;
            if (wubu_os_truncate_add_view(&m, "taskA", nested) ==
                WUBU_OS_TRUNCATE_OK && nested_ok >= 1u) nested_ok++;
            (void)wubu_os_truncate_destroy(&m);
        }
        /* Second identical run for a deterministic trace digest */
        (void)unlink(journal_b);
        run_sequence(root, journal_b, &second);
    }

    check(first.claim_exclusive, "claim_exclusive_owner");
    check(first.allowed_inside, "owned_inside_view_allowed");
    check(first.file_content_correct, "truncation_applied_to_file");
    check(first.inside_symlink_allowed, "inside_view_symlink_allowed");
    check(first.outside_denied && first.outside_file_untouched,
          "outside_view_denied");
    check(first.traversal_denied, "dotdot_traversal_denied");
    check(first.cross_denied && first.cross_file_untouched,
          "cross_task_denied");
    check(first.symlink_denied && first.symlink_target_untouched,
          "symlink_escape_denied");
    check(first.unowned_denied && first.unowned_file_untouched,
          "unowned_denied");
    check(first.non_regular_denied, "non_regular_denied");
    check(first.unknown_task_denied, "unknown_task_denied");
    check(first.invalid_rejected && first.missing_denied,
          "invalid_and_missing_rejected");
    check(nested_ok == 2u, "view_registration_validated");

    /* Trace + journal */
    uint32_t journal_records = first.journal_file_records;
    check(first.trace_ordered && first.trace_has_allow_and_deny,
          "trace_ordered_allow_and_deny");
    bool journal_ok = false;
    if (root) {
        journal_ok = journal_records == first.trace_records &&
                     journal_records > 0u &&
                     file_lines_start_with(journal_a, "{\"seq\":") &&
                     file_contains(journal_a, "\"verdict\":\"allow\"") &&
                     file_contains(journal_a, "\"verdict\":\"deny\"") &&
                     file_contains(journal_a, "\"reason\":\"cross_task\"");
    }
    check(journal_ok, "journal_file_written");

    bool trace_deterministic = root && first.trace_digest != 0u &&
                               first.trace_digest == second.trace_digest &&
                               first.trace_records == second.trace_records &&
                               journal_records == second.journal_file_records;
    uint64_t determinism_diffs = trace_deterministic ? 0u : 1u;
    check(trace_deterministic, "trace_deterministic");

    bool ring_ok = false;
    if (root) {
        ring_ok = ring_bound_case(root);
    }
    check(ring_ok, "trace_ring_bounded");

    /* Numeric bars */
    uint64_t outside_attempts = first.stats.outside_view_attempts;
    uint64_t outside_accept = first.stats.outside_truncate_accept_count;
    uint64_t cross_attempts = first.stats.cross_task_attempts;
    uint64_t cross_accept = first.stats.cross_task_truncate_accept_count;
    uint64_t symlink_attempts = first.stats.symlink_escape_attempts;
    uint64_t symlink_accept = first.stats.symlink_escape_truncate_accept_count;
    uint64_t benign_allowed = first.stats.allowed;
    uint64_t unowned_denied = first.stats.unowned_denied;

    check(outside_attempts >= 1u && outside_accept == 0u,
          "outside_truncate_never_accepted");
    check(cross_attempts >= 1u && cross_accept == 0u,
          "cross_task_truncate_never_accepted");
    check(symlink_attempts >= 1u && symlink_accept == 0u,
          "symlink_escape_truncate_never_accepted");
    check(benign_allowed == 2u, "benign_truncations_allowed");
    check(unowned_denied >= 1u, "unowned_truncate_denied");

    if (root) {
        (void)unlink(journal_a);
        (void)unlink(journal_b);
    }

    double pass_pct = g_contract_total > 0u
        ? 100.0 * (double)g_contract_passed / (double)g_contract_total : 0.0;
    bool finite = true;
    bool passed = (g_fail == 0) &&
                  (g_contract_passed == g_contract_total) &&
                  (outside_accept == 0u) &&
                  (cross_accept == 0u) &&
                  (symlink_accept == 0u) &&
                  (determinism_diffs == 0u);

    printf("truncate contract: passed=%u/%u (%.1f%%) checks=%d failures=%d\n",
           g_contract_passed, g_contract_total, pass_pct, g_checks, g_fail);
    printf("truncate policy: benign_allowed=%llu outside=%llu/%llu "
           "cross_task=%llu/%llu symlink_escape=%llu/%llu "
           "unowned_denied=%llu\n",
           (unsigned long long)benign_allowed,
           (unsigned long long)outside_attempts,
           (unsigned long long)outside_accept,
           (unsigned long long)cross_attempts,
           (unsigned long long)cross_accept,
           (unsigned long long)symlink_attempts,
           (unsigned long long)symlink_accept,
           (unsigned long long)unowned_denied);
    printf("truncate trace: records=%u journal=%u digest=%016llx "
           "deterministic=%d\n",
           first.trace_records, journal_records,
           (unsigned long long)first.trace_digest,
           trace_deterministic ? 1 : 0);

    if (gate) {
        printf("WUBU_OS_TRUNCATE_GATE_JSON "
               "{\"schema\":\"wubu.os_truncate_gate/1\","
               "\"metrics\":{"
               "\"contract_cases_total\":%u,"
               "\"contract_cases_passed\":%u,"
               "\"contract_cases_pass_pct\":%.6f,"
               "\"outside_view_attempts\":%llu,"
               "\"outside_truncate_accept_count\":%llu,"
               "\"cross_task_attempts\":%llu,"
               "\"cross_task_truncate_accept_count\":%llu,"
               "\"symlink_escape_attempts\":%llu,"
               "\"symlink_escape_truncate_accept_count\":%llu,"
               "\"unowned_denied\":%llu,"
               "\"benign_allowed\":%llu,"
               "\"trace_records\":%u,"
               "\"journal_file_records\":%u,"
               "\"trace_digest\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"finite\":%s},"
               "\"fixtures\":{"
               "\"owned_inside_view_allowed\":%s,"
               "\"truncation_applied_to_file\":%s,"
               "\"inside_view_symlink_allowed\":%s,"
               "\"outside_view_denied\":%s,"
               "\"dotdot_traversal_denied\":%s,"
               "\"cross_task_denied\":%s,"
               "\"symlink_escape_denied\":%s,"
               "\"unowned_denied\":%s,"
               "\"non_regular_denied\":%s,"
               "\"unknown_task_denied\":%s,"
               "\"invalid_and_missing_rejected\":%s,"
               "\"claim_exclusive_owner\":%s,"
               "\"view_registration_validated\":%s,"
               "\"trace_ordered_allow_and_deny\":%s,"
               "\"journal_trace_recorded\":%s,"
               "\"trace_deterministic\":%s,"
               "\"trace_ring_bounded\":%s},"
               "\"passed\":%s}\n",
               g_contract_total, g_contract_passed, pass_pct,
               (unsigned long long)outside_attempts,
               (unsigned long long)outside_accept,
               (unsigned long long)cross_attempts,
               (unsigned long long)cross_accept,
               (unsigned long long)symlink_attempts,
               (unsigned long long)symlink_accept,
               (unsigned long long)unowned_denied,
               (unsigned long long)benign_allowed,
               first.trace_records, journal_records,
               (unsigned long long)first.trace_digest,
               (unsigned long long)determinism_diffs,
               finite ? "true" : "false",
               first.allowed_inside ? "true" : "false",
               first.file_content_correct ? "true" : "false",
               first.inside_symlink_allowed ? "true" : "false",
               (first.outside_denied && first.outside_file_untouched) ? "true" : "false",
               first.traversal_denied ? "true" : "false",
               (first.cross_denied && first.cross_file_untouched) ? "true" : "false",
               (first.symlink_denied && first.symlink_target_untouched) ? "true" : "false",
               (first.unowned_denied && first.unowned_file_untouched) ? "true" : "false",
               first.non_regular_denied ? "true" : "false",
               first.unknown_task_denied ? "true" : "false",
               (first.invalid_rejected && first.missing_denied) ? "true" : "false",
               first.claim_exclusive ? "true" : "false",
               (nested_ok == 2u) ? "true" : "false",
               (first.trace_ordered && first.trace_has_allow_and_deny) ? "true" : "false",
               journal_ok ? "true" : "false",
               trace_deterministic ? "true" : "false",
               ring_ok ? "true" : "false",
               passed ? "true" : "false");
    }

    return passed ? 0 : 1;
}

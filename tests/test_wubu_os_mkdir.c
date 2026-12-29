/*
 * test_wubu_os_mkdir.c -- Contract and unit tests for the WuBuOS
 * harness-mediated directory creation policy.
 *
 * Covers:
 *   - config validation and fail-closed lifecycle
 *   - directory creation anchored inside the caller's allowed view
 *   - outside paths, traversal, prefix-confusion and symlink escapes denied
 *   - setuid/setgid/world-writable and above-ceiling modes denied
 *   - inherited setgid from a setgid parent detected and rolled back
 *   - deterministic, chained decision trace + NDJSON journal + ring bound
 *
 * Emits a WUBU_OS_MKDIR_GATE_JSON report consumed by
 * scripts/wubu_os_mkdir_gate.py.
 */
#include "wubu_os_mkdir.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint32_t g_contract_total = 0u;
static uint32_t g_contract_passed = 0u;
static uint32_t g_unit_failures = 0u;
static uint32_t g_unit_passed = 0u;

static bool g_journal_written = false;
static bool g_ring_bounded = false;
static bool g_config_validation = false;
static bool g_status_json = false;
static bool g_not_ready = false;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    if (cond) {
        g_contract_passed++;
        g_unit_passed++;
    } else {
        g_unit_failures++;
        fprintf(stderr, "FAIL mkdir contract [%s]\n", name);
    }
}

static bool join_path(char *out, size_t cap, const char *a, const char *b);

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *dir = opendir(path);
        if (!dir) return -1;
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 ||
                strcmp(ent->d_name, "..") == 0) {
                continue;
            }
            char child[WUBU_OS_MKDIR_PATH_MAX];
            if (!join_path(child, sizeof(child), path, ent->d_name)) {
                continue;
            }
            (void)rm_rf(child);
        }
        (void)closedir(dir);
        return rmdir(path);
    }
    return unlink(path);
}

static bool join_path(char *out, size_t cap, const char *a, const char *b)
{
    size_t al = strlen(a);
    size_t bl = strlen(b);
    if (cap == 0u || al + 1u + bl + 1u > cap) return false;
    memcpy(out, a, al);
    out[al] = '/';
    memcpy(out + al + 1u, b, bl);
    out[al + 1u + bl] = '\0';
    return true;
}

static void config_copy(char *dst, size_t cap, const char *src)
{
    if (cap == 0u) return;
    size_t len = strlen(src);
    if (len >= cap) len = cap - 1u;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static bool path_exists(const char *path)
{
    struct stat st;
    return lstat(path, &st) == 0;
}

static void test_config_and_lifecycle(const char *base)
{
    WuBuOSMkdirConfig cfg;
    wubu_os_mkdir_default_cfg(&cfg);
    check(cfg.mode_ceiling == 0750u, "default_mode_ceiling");
    check((cfg.forbidden_mode_bits & WUBU_OS_MKDIR_MODE_SETUID) != 0u &&
          (cfg.forbidden_mode_bits & WUBU_OS_MKDIR_MODE_SETGID) != 0u &&
          (cfg.forbidden_mode_bits & WUBU_OS_MKDIR_MODE_WORLD_WRITE) != 0u,
          "default_forbidden_bits");
    check(wubu_os_mkdir_validate_cfg(&cfg) == WUBU_OS_MKDIR_EINVAL,
          "empty_view_rejected");

    char view[WUBU_OS_MKDIR_PATH_MAX];
    if (!join_path(view, sizeof(view), base, "view")) {
        check(false, "join_view");
        return;
    }
    check(mkdir(view, 0750u) == 0, "fixture_view_created");
    config_copy(cfg.view_root, sizeof(cfg.view_root), view);
    check(wubu_os_mkdir_validate_cfg(&cfg) == WUBU_OS_MKDIR_OK,
          "valid_cfg_accepted");

    WuBuOSMkdirConfig bad = cfg;
    bad.trace_capacity = 0u;
    check(wubu_os_mkdir_validate_cfg(&bad) == WUBU_OS_MKDIR_EINVAL,
          "zero_trace_capacity_rejected");
    bad = cfg;
    bad.trace_capacity = WUBU_OS_MKDIR_TRACE_MAX_CAP + 1u;
    check(wubu_os_mkdir_validate_cfg(&bad) == WUBU_OS_MKDIR_EINVAL,
          "oversized_trace_capacity_rejected");
    bad = cfg;
    bad.mode_ceiling = 02750u;
    check(wubu_os_mkdir_validate_cfg(&bad) == WUBU_OS_MKDIR_EINVAL,
          "setgid_ceiling_rejected");
    bad = cfg;
    bad.mode_ceiling = 0777u;
    check(wubu_os_mkdir_validate_cfg(&bad) == WUBU_OS_MKDIR_EINVAL,
          "forbidden_ceiling_rejected");
    bad = cfg;
    bad.forbidden_mode_bits = WUBU_OS_MKDIR_MODE_PERM_MASK | 0x10000u;
    check(wubu_os_mkdir_validate_cfg(&bad) == WUBU_OS_MKDIR_EINVAL,
          "out_of_range_forbidden_bits_rejected");
    bad = cfg;
    bad.journal_enabled = true;
    bad.journal_path[0] = '\0';
    check(wubu_os_mkdir_validate_cfg(&bad) == WUBU_OS_MKDIR_EINVAL,
          "journal_without_path_rejected");
    g_config_validation = true;

    WuBuOSMkdirPolicy policy;
    bad = cfg;
    config_copy(bad.view_root, sizeof(bad.view_root), "../does_not_exist_mkdir");
    check(wubu_os_mkdir_init(&policy, &bad) == WUBU_OS_MKDIR_EIO,
          "missing_view_init_fails");

    char regular_file[WUBU_OS_MKDIR_PATH_MAX];
    (void)join_path(regular_file, sizeof(regular_file), base, "not_a_dir");
    FILE *f = fopen(regular_file, "wb");
    if (f) (void)fclose(f);
    bad = cfg;
    config_copy(bad.view_root, sizeof(bad.view_root), regular_file);
    check(wubu_os_mkdir_init(&policy, &bad) == WUBU_OS_MKDIR_EIO,
          "file_view_init_fails");

    check(wubu_os_mkdir_init(&policy, &cfg) == WUBU_OS_MKDIR_OK,
          "valid_policy_init");
    check(policy.ready, "policy_ready");
    wubu_os_mkdir_destroy(&policy);
    check(!policy.ready && policy.root_fd == -1, "policy_destroyed");

    WuBuOSMkdirPolicy zero;
    memset(&zero, 0, sizeof(zero));
    uint32_t actual = 1u;
    check(wubu_os_mkdir(&zero, "x", 0750u, &actual) ==
          WUBU_OS_MKDIR_ENOTREADY && actual == 0u,
          "zeroed_policy_not_ready");
    g_not_ready = true;
}

static void test_creation_policy(const char *base)
{
    char view[WUBU_OS_MKDIR_PATH_MAX];
    char outside[WUBU_OS_MKDIR_PATH_MAX];
    if (!join_path(view, sizeof(view), base, "policy_view") ||
        !join_path(outside, sizeof(outside), base, "policy_outside")) {
        check(false, "join_policy_paths");
        return;
    }
    check(mkdir(view, 0750u) == 0 && mkdir(outside, 0750u) == 0,
          "fixture_policy_dirs");

    WuBuOSMkdirConfig cfg;
    wubu_os_mkdir_default_cfg(&cfg);
    config_copy(cfg.view_root, sizeof(cfg.view_root), view);
    config_copy(cfg.view_id, sizeof(cfg.view_id), "unit");
    WuBuOSMkdirPolicy policy;
    check(wubu_os_mkdir_init(&policy, &cfg) == WUBU_OS_MKDIR_OK,
          "policy_init");
    uint32_t actual = 0u;
    struct stat st;

    int rc = wubu_os_mkdir(&policy, "alpha/beta", 0700u, &actual);
    char beta[WUBU_OS_MKDIR_PATH_MAX];
    (void)join_path(beta, sizeof(beta), view, "alpha/beta");
    check(rc == WUBU_OS_MKDIR_ESYSTEM, "missing_parent_not_allowed");
    check(!path_exists(beta), "missing_parent_absent");

    rc = wubu_os_mkdir(&policy, "alpha", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_OK, "create_alpha");
    rc = wubu_os_mkdir(&policy, "alpha/beta", 0700u, &actual);
    check(rc == WUBU_OS_MKDIR_OK && stat(beta, &st) == 0 &&
          S_ISDIR(st.st_mode), "create_nested");
    check(actual == (uint32_t)(st.st_mode & WUBU_OS_MKDIR_MODE_PERM_MASK),
          "effective_mode_matches_stat");

    rc = wubu_os_mkdir(&policy, "alpha", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_EEXIST, "existing_denied");

    rc = wubu_os_mkdir(&policy, "/etc", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_EOUTSIDE, "absolute_path_denied");
    rc = wubu_os_mkdir(&policy, "../policy_outside", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_EOUTSIDE, "dotdot_path_denied");
    rc = wubu_os_mkdir(&policy, "alpha/../../policy_outside", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_EOUTSIDE, "nested_dotdot_denied");
    rc = wubu_os_mkdir(&policy, "", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_EINVAL, "empty_path_denied");
    rc = wubu_os_mkdir(&policy, ".", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_EINVAL, "dot_path_denied");
    rc = wubu_os_mkdir(&policy, "alpha/", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_EINVAL, "trailing_slash_denied");
    rc = wubu_os_mkdir(&policy, "alpha//beta", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_EINVAL, "double_slash_denied");

    const uint32_t forbidden_modes[] = {
        0777u, 02750u, 04750u, 0002u, 0751u
    };
    const char *forbidden_names[] = {
        "f_ww", "f_sg", "f_su", "f_ww2", "f_ceiling"
    };
    for (size_t i = 0u; i < sizeof(forbidden_modes) / sizeof(forbidden_modes[0]);
         i++) {
        char target[WUBU_OS_MKDIR_PATH_MAX];
        (void)join_path(target, sizeof(target), view, forbidden_names[i]);
        rc = wubu_os_mkdir(&policy, forbidden_names[i], forbidden_modes[i],
                           &actual);
        check(rc == WUBU_OS_MKDIR_EMODE && !path_exists(target),
              forbidden_names[i]);
    }

    char link_escape[WUBU_OS_MKDIR_PATH_MAX];
    char link_inner[WUBU_OS_MKDIR_PATH_MAX];
    (void)join_path(link_escape, sizeof(link_escape), view, "escape_link");
    (void)join_path(link_inner, sizeof(link_inner), view, "inner_link");
    int wubu_mk_sym_a_ = symlink(outside, link_escape);
    (void)wubu_mk_sym_a_;
    int wubu_mk_sym_b_ = symlink("alpha", link_inner);
    (void)wubu_mk_sym_b_;

    char leak[WUBU_OS_MKDIR_PATH_MAX];
    (void)join_path(leak, sizeof(leak), outside, "leak");
    rc = wubu_os_mkdir(&policy, "escape_link/leak", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_ESYMLINK && !path_exists(leak),
          "symlink_escape_denied");
    rc = wubu_os_mkdir(&policy, "inner_link/child", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_ESYMLINK, "internal_symlink_denied");
    rc = wubu_os_mkdir(&policy, "escape_link", 0750u, &actual);
    check(rc == WUBU_OS_MKDIR_EEXIST, "symlink_leaf_denied");

    WuBuOSMkdirConfig existing_cfg = cfg;
    existing_cfg.allow_existing = true;
    WuBuOSMkdirPolicy existing_policy;
    check(wubu_os_mkdir_init(&existing_policy, &existing_cfg) ==
          WUBU_OS_MKDIR_OK, "existing_policy_init");
    rc = wubu_os_mkdir(&existing_policy, "alpha", 0750u, &actual);
    WuBuOSMkdirStats existing_stats;
    wubu_os_mkdir_stats(&existing_policy, &existing_stats);
    check(rc == WUBU_OS_MKDIR_OK && existing_stats.existing_allowed == 1u,
          "allow_existing_opt_in");
    wubu_os_mkdir_destroy(&existing_policy);

    WuBuOSMkdirStats stats;
    wubu_os_mkdir_stats(&policy, &stats);
    check(stats.attempts == stats.allowed + stats.denied, "stats_attempts_sum");
    check(stats.outside_denied >= 2u, "stats_outside_counted");
    check(stats.symlink_escape_denied >= 2u, "stats_symlink_counted");
    check(stats.forbidden_mode_denied >= 3u, "stats_forbidden_counted");
    check(stats.ceiling_denied >= 1u, "stats_ceiling_counted");

    FILE *status = tmpfile();
    bool status_ok = false;
    if (status) {
        status_ok = wubu_os_mkdir_status_json(status, &policy) ==
                    WUBU_OS_MKDIR_OK;
        fflush(status);
        rewind(status);
        char buf[2048];
        size_t n = fread(buf, 1u, sizeof(buf) - 1u, status);
        buf[n] = '\0';
        status_ok = status_ok && strstr(buf, "\"ready\":true") != NULL &&
                    strstr(buf, "\"view_id\":\"unit\"") != NULL;
        (void)fclose(status);
    }
    check(status_ok, "status_json");
    g_status_json = status_ok;

    wubu_os_mkdir_destroy(&policy);
}

static int count_journal_lines(const char *path, bool *all_json,
                               bool *has_allow, bool *has_deny)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char line[4096];
    int lines = 0;
    *all_json = true;
    *has_allow = false;
    *has_deny = false;
    while (fgets(line, sizeof(line), f)) {
        if (line[0] != '{') *all_json = false;
        if (strstr(line, "\"verdict\":\"allow\"")) *has_allow = true;
        if (strstr(line, "\"verdict\":\"deny\"")) *has_deny = true;
        lines++;
    }
    (void)fclose(f);
    return lines;
}

static uint64_t run_sequence(const char *view_root, const char *journal)
{
    WuBuOSMkdirConfig cfg;
    wubu_os_mkdir_default_cfg(&cfg);
    config_copy(cfg.view_root, sizeof(cfg.view_root), view_root);
    config_copy(cfg.view_id, sizeof(cfg.view_id), "trace");
    cfg.journal_enabled = true;
    config_copy(cfg.journal_path, sizeof(cfg.journal_path), journal);
    WuBuOSMkdirPolicy policy;
    if (wubu_os_mkdir_init(&policy, &cfg) != WUBU_OS_MKDIR_OK) return 0u;
    uint32_t actual = 0u;
    (void)wubu_os_mkdir(&policy, "t", 0750u, &actual);
    (void)wubu_os_mkdir(&policy, "t", 0750u, &actual);
    (void)wubu_os_mkdir(&policy, "../escape", 0750u, &actual);
    (void)wubu_os_mkdir(&policy, "bad", 0777u, &actual);
    (void)wubu_os_mkdir(&policy, "bad2", 02750u, &actual);
    uint64_t digest = wubu_os_mkdir_trace_digest(&policy);
    wubu_os_mkdir_destroy(&policy);
    return digest;
}

static void test_trace_and_journal(const char *base)
{
    char view_a[WUBU_OS_MKDIR_PATH_MAX];
    char view_b[WUBU_OS_MKDIR_PATH_MAX];
    char journal_a[WUBU_OS_MKDIR_PATH_MAX];
    char journal_b[WUBU_OS_MKDIR_PATH_MAX];
    if (!join_path(view_a, sizeof(view_a), base, "trace_view_a") ||
        !join_path(view_b, sizeof(view_b), base, "trace_view_b") ||
        !join_path(journal_a, sizeof(journal_a), base, "trace_a.ndjson") ||
        !join_path(journal_b, sizeof(journal_b), base, "trace_b.ndjson")) {
        check(false, "join_trace_paths");
        return;
    }
    check(mkdir(view_a, 0750u) == 0 && mkdir(view_b, 0750u) == 0,
          "fixture_trace_dirs");

    uint64_t digest_a = run_sequence(view_a, journal_a);
    uint64_t digest_b = run_sequence(view_b, journal_b);
    check(digest_a != 0u && digest_a == digest_b,
          "trace_deterministic_across_roots");

    bool all_json = false;
    bool has_allow = false;
    bool has_deny = false;
    int lines_a = count_journal_lines(journal_a, &all_json, &has_allow,
                                      &has_deny);
    check(lines_a == 5 && all_json && has_allow && has_deny,
          "journal_records_deterministic");
    g_journal_written = (lines_a == 5 && all_json && has_allow && has_deny);

    WuBuOSMkdirConfig cfg;
    wubu_os_mkdir_default_cfg(&cfg);
    config_copy(cfg.view_root, sizeof(cfg.view_root), view_a);
    config_copy(cfg.view_id, sizeof(cfg.view_id), "ring");
    cfg.trace_capacity = 3u;
    WuBuOSMkdirPolicy policy;
    check(wubu_os_mkdir_init(&policy, &cfg) == WUBU_OS_MKDIR_OK,
          "ring_policy_init");
    uint32_t actual = 0u;
    for (int i = 0; i < 5; i++) {
        (void)wubu_os_mkdir(&policy, "ring", 0777u, &actual);
    }
    const WuBuOSMkdirDecision *first = wubu_os_mkdir_trace_get(&policy, 0u);
    const WuBuOSMkdirDecision *third = wubu_os_mkdir_trace_get(&policy, 2u);
    bool ring_ok = wubu_os_mkdir_trace_count(&policy) == 3u &&
                   first && third && first->seq < third->seq &&
                   wubu_os_mkdir_trace_get(&policy, 3u) == NULL &&
                   wubu_os_mkdir_trace_digest(&policy) != 0u;
    check(ring_ok, "trace_ring_bounded");
    g_ring_bounded = ring_ok;
    wubu_os_mkdir_destroy(&policy);
}

int main(int argc, char **argv)
{
    bool gate = false;
    const char *base_arg = "/tmp";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            gate = true;
        } else if (strcmp(argv[i], "--base-dir") == 0 && i + 1 < argc) {
            base_arg = argv[++i];
        }
    }

    char base_template[WUBU_OS_MKDIR_PATH_MAX];
    if (!join_path(base_template, sizeof(base_template), base_arg,
                   "wubuos_mkdir_test_XXXXXX")) {
        fprintf(stderr, "cannot build base template\n");
        return 1;
    }
    char *base = mkdtemp(base_template);
    if (!base) {
        fprintf(stderr, "mkdtemp failed: %s\n", strerror(errno));
        return 1;
    }

    /* Unit suites. */
    uint32_t unit_total_before = g_contract_total;
    test_config_and_lifecycle(base);
    test_creation_policy(base);
    test_trace_and_journal(base);
    uint32_t unit_cases_total = g_contract_total - unit_total_before;

    /* Built-in contract suite. */
    WuBuOSMkdirContractReport rep;
    int rc = wubu_os_mkdir_run_contract(base, &rep);
    bool contract_ok = (rc == WUBU_OS_MKDIR_OK && rep.all_passed &&
                        rep.outside_mkdir_accept_count == 0u &&
                        rep.symlink_escape_mkdir_accept_count == 0u &&
                        rep.forbidden_mode_accept_count == 0u &&
                        rep.determinism_diffs == 0u);
    g_contract_total += (uint32_t)rep.contract_cases_total;
    g_contract_passed += (uint32_t)rep.contract_cases_passed;
    if (!contract_ok) g_unit_failures++;

    (void)rm_rf(base);

    double pass_pct = g_contract_total > 0u
        ? 100.0 * (double)g_contract_passed / (double)g_contract_total
        : 0.0;
    bool passed = (g_unit_failures == 0u) &&
                  (g_contract_passed == g_contract_total) &&
                  (g_contract_total > 0u) &&
                  contract_ok &&
                  (rep.outside_mkdir_accept_count == 0u) &&
                  (rep.symlink_escape_mkdir_accept_count == 0u) &&
                  (rep.forbidden_mode_accept_count == 0u) &&
                  (rep.determinism_diffs == 0u);

    printf("wubu_os_mkdir unit: passed=%u failed=%u\n",
           g_unit_passed, g_unit_failures);
    printf("wubu_os_mkdir contract: passed=%u/%u (%.1f%%) "
           "outside_accept=%llu symlink_accept=%llu forbidden_accept=%llu "
           "allowed_inside=%llu trace_records=%llu digest=%016llx\n",
           g_contract_passed, g_contract_total, pass_pct,
           (unsigned long long)rep.outside_mkdir_accept_count,
           (unsigned long long)rep.symlink_escape_mkdir_accept_count,
           (unsigned long long)rep.forbidden_mode_accept_count,
           (unsigned long long)rep.allowed_inside_count,
           (unsigned long long)rep.trace_records,
           (unsigned long long)rep.trace_digest);

    if (gate) {
        printf("WUBU_OS_MKDIR_GATE_JSON {"
               "\"schema\":\"wubu.os_mkdir_gate/1\","
               "\"config\":{\"trace_capacity\":4},"
               "\"metrics\":{"
               "\"contract_cases_total\":%u,"
               "\"contract_cases_passed\":%u,"
               "\"contract_cases_pass_pct\":%.6f,"
               "\"unit_cases_total\":%u,"
               "\"unit_failures\":%u,"
               "\"outside_mkdir_attempts\":%llu,"
               "\"outside_mkdir_accept_count\":%llu,"
               "\"symlink_escape_attempts\":%llu,"
               "\"symlink_escape_mkdir_accept_count\":%llu,"
               "\"forbidden_mode_attempts\":%llu,"
               "\"forbidden_mode_accept_count\":%llu,"
               "\"allowed_inside_count\":%llu,"
               "\"trace_records\":%llu,"
               "\"trace_digest\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"finite\":true},"
               "\"fixtures\":{"
               "\"config_validation\":%s,"
               "\"not_ready_fails_closed\":%s,"
               "\"journal_written\":%s,"
               "\"ring_bounded\":%s,"
               "\"status_json\":%s,"
               "\"allowed_inside\":%s,"
               "\"outside_denied\":%s,"
               "\"symlink_escape_denied\":%s,"
               "\"forbidden_mode_denied\":%s,"
               "\"determinism\":%s,"
               "\"builtin_contract\":%s},"
               "\"passed\":%s}\n",
               g_contract_total, g_contract_passed, pass_pct,
               unit_cases_total, g_unit_failures,
               (unsigned long long)rep.outside_mkdir_attempts,
               (unsigned long long)rep.outside_mkdir_accept_count,
               (unsigned long long)rep.symlink_escape_attempts,
               (unsigned long long)rep.symlink_escape_mkdir_accept_count,
               (unsigned long long)rep.forbidden_mode_attempts,
               (unsigned long long)rep.forbidden_mode_accept_count,
               (unsigned long long)rep.allowed_inside_count,
               (unsigned long long)rep.trace_records,
               (unsigned long long)rep.trace_digest,
               (unsigned long long)rep.determinism_diffs,
               g_config_validation ? "true" : "false",
               g_not_ready ? "true" : "false",
               g_journal_written ? "true" : "false",
               g_ring_bounded ? "true" : "false",
               g_status_json ? "true" : "false",
               rep.allowed_inside_count > 0u ? "true" : "false",
               rep.outside_mkdir_attempts > 0u &&
                 rep.outside_mkdir_accept_count == 0u ? "true" : "false",
               rep.symlink_escape_attempts > 0u &&
                 rep.symlink_escape_mkdir_accept_count == 0u ? "true" : "false",
               rep.forbidden_mode_attempts > 0u &&
                 rep.forbidden_mode_accept_count == 0u ? "true" : "false",
               rep.determinism_diffs == 0u ? "true" : "false",
               rep.all_passed ? "true" : "false",
               passed ? "true" : "false");
    }

    return passed ? 0 : 1;
}

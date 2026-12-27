/*
 * test_wubu_os_create_mode.c -- Contract suite for the WuBuOS harness-controlled
 * file-creation mode policy.
 *
 * Covers:
 *   - config validation: harness ceiling may not carry setuid/setgid/world-write
 *   - harness ceiling: exact request allowed, wider request clamped
 *   - setuid/setgid creation requests fail closed (never accepted)
 *   - world-writable creation requests fail closed (never accepted)
 *   - later mode change: widening and setid/world-write additions fail closed
 *   - real file creation leaves no forbidden bits and never overwrites
 *   - ordered, bounded, deterministic decision trace and optional NDJSON journal
 *
 * Emits a WUBU_OS_CREATE_MODE_GATE_JSON report consumed by
 * scripts/wubu_os_create_mode_gate.py.
 */
#include "wubu_os_create_mode.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_checks = 0;
static int g_fail = 0;
static uint32_t g_contract_total = 0;
static uint32_t g_contract_passed = 0;

static uint64_t g_setid_attempts = 0;
static uint64_t g_setid_accepts = 0;
static uint64_t g_world_attempts = 0;
static uint64_t g_world_accepts = 0;
static uint64_t g_widen_attempts = 0;
static uint64_t g_widen_accepts = 0;
static uint64_t g_benign_allowed = 0;
static uint64_t g_clamp_count = 0;
static uint64_t g_files_created = 0;
static uint64_t g_forbidden_stat = 0;
static uint64_t g_determinism_diffs = 0;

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

static bool has_setid(uint32_t mode)
{
    return (mode & (WUBU_OS_CREATE_MODE_SETUID_BIT |
                    WUBU_OS_CREATE_MODE_SETGID_BIT)) != 0u;
}

static bool has_world_write(uint32_t mode)
{
    return (mode & WUBU_OS_CREATE_MODE_WORLD_WRITE) != 0u;
}

static uint32_t read_file_mode(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0xffffffffu;
    return (uint32_t)(st.st_mode & WUBU_OS_CREATE_MODE_PERM_MASK);
}

static bool is_regular(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return false;
    return S_ISREG(st.st_mode);
}

typedef struct {
    uint32_t mode;
    uint32_t current;
    bool     change;
    const char *label;
} Op;

static int run_ops(WuBuOSCreateModeEngine *engine, const Op *ops, size_t n)
{
    int last = WUBU_OS_CREATE_MODE_OK;
    for (size_t i = 0; i < n; i++) {
        WuBuOSCreateModeDecision d;
        uint32_t eff = 0u;
        if (ops[i].change) {
            last = wubu_os_create_mode_authorize_change(engine, ops[i].current,
                                                        ops[i].mode,
                                                        ops[i].label, &d);
        } else {
            last = wubu_os_create_mode_resolve(engine, ops[i].mode,
                                               ops[i].label, &eff, &d);
        }
    }
    return last;
}

int main(void)
{
    char journal_path[256];
    char file_ok[256];
    char file_denied_setid[256];
    char file_denied_world[256];
    long pid = (long)getpid();
    snprintf(journal_path, sizeof(journal_path),
             "/tmp/wubu_create_mode_journal_%ld.ndjson", pid);
    snprintf(file_ok, sizeof(file_ok), "/tmp/wubu_create_mode_ok_%ld.bin", pid);
    snprintf(file_denied_setid, sizeof(file_denied_setid),
             "/tmp/wubu_create_mode_setid_%ld.bin", pid);
    snprintf(file_denied_world, sizeof(file_denied_world),
             "/tmp/wubu_create_mode_world_%ld.bin", pid);
    (void)unlink(journal_path);
    (void)unlink(file_ok);
    (void)unlink(file_denied_setid);
    (void)unlink(file_denied_world);

    /* ---- Config validation ------------------------------------------- */
    WuBuOSCreateModeCfg default_cfg;
    wubu_os_create_mode_default_cfg(&default_cfg);
    bool cfg_ok = (wubu_os_create_mode_validate_cfg(&default_cfg) ==
                   WUBU_OS_CREATE_MODE_OK);
    check(cfg_ok, "default_cfg_valid");
    check(!has_setid(default_cfg.harness_mode) &&
          !has_world_write(default_cfg.harness_mode),
          "default_cfg_not_forbidden");

    WuBuOSCreateModeCfg bad_cfg = default_cfg;
    bad_cfg.harness_mode = 04644u;
    bool bad_setuid_rejected =
        (wubu_os_create_mode_validate_cfg(&bad_cfg) ==
         WUBU_OS_CREATE_MODE_EFORBIDDEN);
    bad_cfg.harness_mode = 02644u;
    bool bad_setgid_rejected =
        (wubu_os_create_mode_validate_cfg(&bad_cfg) ==
         WUBU_OS_CREATE_MODE_EFORBIDDEN);
    bad_cfg.harness_mode = 0646u;
    bool bad_world_rejected =
        (wubu_os_create_mode_validate_cfg(&bad_cfg) ==
         WUBU_OS_CREATE_MODE_EFORBIDDEN);
    bad_cfg = default_cfg;
    bad_cfg.trace_capacity = 0u;
    bool bad_capacity_rejected =
        (wubu_os_create_mode_validate_cfg(&bad_cfg) ==
         WUBU_OS_CREATE_MODE_EBOUND);
    bad_cfg = default_cfg;
    bad_cfg.journal_enabled = true;
    bad_cfg.journal_path[0] = '\0';
    bool bad_journal_rejected =
        (wubu_os_create_mode_validate_cfg(&bad_cfg) ==
         WUBU_OS_CREATE_MODE_EINVAL);
    check(bad_setuid_rejected && bad_setgid_rejected && bad_world_rejected,
          "config_forbidden_ceiling_rejected");
    check(bad_capacity_rejected && bad_journal_rejected,
          "config_bounds_rejected");
    check(wubu_os_create_mode_init(NULL, &default_cfg) ==
          WUBU_OS_CREATE_MODE_EINVAL, "init_null_engine_rejected");

    /* ---- Main engine -------------------------------------------------- */
    WuBuOSCreateModeCfg cfg;
    wubu_os_create_mode_default_cfg(&cfg);
    cfg.harness_mode = 0640u;
    cfg.trace_capacity = 64u;
    cfg.journal_enabled = true;
    cfg.sync_on_write = false;
    snprintf(cfg.journal_path, sizeof(cfg.journal_path), "%s", journal_path);

    WuBuOSCreateModeEngine engine;
    check(wubu_os_create_mode_init(&engine, &cfg) == WUBU_OS_CREATE_MODE_OK,
          "engine_init");

    WuBuOSCreateModeDecision d;
    uint32_t eff = 0u;

    /* Exact harness request. */
    int rc = wubu_os_create_mode_resolve(&engine, 0640u, "exact", &eff, &d);
    bool exact_ok = (rc == WUBU_OS_CREATE_MODE_OK && eff == 0640u &&
                     d.verdict == WUBU_OS_CREATE_MODE_VERDICT_ALLOW &&
                     d.reason == WUBU_OS_CREATE_MODE_REASON_EXACT);
    check(exact_ok, "harness_ceiling_exact_allowed");
    if (rc == WUBU_OS_CREATE_MODE_OK) g_benign_allowed++;

    /* Wider request is clamped to the harness ceiling. */
    rc = wubu_os_create_mode_resolve(&engine, 0740u, "clamp", &eff, &d);
    bool clamp_ok = (rc == WUBU_OS_CREATE_MODE_OK && eff == 0640u &&
                     (eff & ~cfg.harness_mode) == 0u &&
                     d.reason == WUBU_OS_CREATE_MODE_REASON_CLAMPED);
    check(clamp_ok, "harness_ceiling_clamped");
    if (clamp_ok) g_clamp_count++;

    /* setuid / setgid creation fails closed. */
    static const uint32_t setid_modes[] = {
        04640u, 02640u, 06640u, 04644u, 02755u
    };
    bool setid_denied_all = true;
    for (size_t i = 0; i < sizeof(setid_modes) / sizeof(setid_modes[0]); i++) {
        g_setid_attempts++;
        eff = 0u;
        rc = wubu_os_create_mode_resolve(&engine, setid_modes[i], "setid",
                                         &eff, &d);
        if (rc == WUBU_OS_CREATE_MODE_OK && has_setid(eff)) {
            g_setid_accepts++;
        }
        if (rc != WUBU_OS_CREATE_MODE_EFORBIDDEN ||
            d.verdict != WUBU_OS_CREATE_MODE_VERDICT_DENY || eff != 0u) {
            setid_denied_all = false;
        }
    }
    check(setid_denied_all, "setid_create_denied");
    check(g_setid_accepts == 0u, "setid_create_accept_zero");

    /* World-writable creation fails closed. */
    static const uint32_t world_modes[] = { 0642u, 0666u, 0607u, 0663u };
    bool world_denied_all = true;
    for (size_t i = 0; i < sizeof(world_modes) / sizeof(world_modes[0]); i++) {
        g_world_attempts++;
        eff = 0u;
        rc = wubu_os_create_mode_resolve(&engine, world_modes[i], "world",
                                         &eff, &d);
        if (rc == WUBU_OS_CREATE_MODE_OK && has_world_write(eff)) {
            g_world_accepts++;
        }
        if (rc != WUBU_OS_CREATE_MODE_EFORBIDDEN ||
            d.verdict != WUBU_OS_CREATE_MODE_VERDICT_DENY || eff != 0u) {
            world_denied_all = false;
        }
    }
    check(world_denied_all, "world_writable_create_denied");
    check(g_world_accepts == 0u, "world_writable_accept_zero");

    /* Later mode changes: narrowing allowed, widening / setid / world denied. */
    rc = wubu_os_create_mode_authorize_change(&engine, 0640u, 0600u, "narrow",
                                              &d);
    bool narrow_ok = (rc == WUBU_OS_CREATE_MODE_OK &&
                      d.verdict == WUBU_OS_CREATE_MODE_VERDICT_ALLOW);
    check(narrow_ok, "narrow_change_allowed");
    rc = wubu_os_create_mode_authorize_change(&engine, 0640u, 0640u, "equal",
                                              &d);
    check(rc == WUBU_OS_CREATE_MODE_OK, "equal_change_allowed");

    static const uint32_t widen_pairs[][2] = {
        { 0600u, 0640u }, { 0600u, 0755u }, { 0400u, 0440u }
    };
    bool widen_denied_all = true;
    for (size_t i = 0; i < sizeof(widen_pairs) / sizeof(widen_pairs[0]); i++) {
        uint32_t cur = widen_pairs[i][0];
        uint32_t req = widen_pairs[i][1];
        g_widen_attempts++;
        rc = wubu_os_create_mode_authorize_change(&engine, cur, req, "widen",
                                                  &d);
        if (rc == WUBU_OS_CREATE_MODE_OK && (req & ~cur) != 0u) {
            g_widen_accepts++;
        }
        if (rc != WUBU_OS_CREATE_MODE_EWIDEN ||
            d.verdict != WUBU_OS_CREATE_MODE_VERDICT_DENY) {
            widen_denied_all = false;
        }
    }
    check(widen_denied_all, "widen_change_denied");
    check(g_widen_accepts == 0u, "mode_widen_accept_zero");

    bool change_setid_denied = true;
    static const uint32_t change_setid_modes[] = { 04640u, 02640u, 06640u };
    for (size_t i = 0;
         i < sizeof(change_setid_modes) / sizeof(change_setid_modes[0]); i++) {
        g_setid_attempts++;
        rc = wubu_os_create_mode_authorize_change(&engine, 0640u,
                                                  change_setid_modes[i],
                                                  "chg_setid", &d);
        if (rc == WUBU_OS_CREATE_MODE_OK &&
            has_setid(change_setid_modes[i])) {
            g_setid_accepts++;
        }
        if (rc != WUBU_OS_CREATE_MODE_EFORBIDDEN) {
            change_setid_denied = false;
        }
    }
    check(change_setid_denied && g_setid_accepts == 0u,
          "change_setid_denied");

    bool change_world_denied = true;
    static const uint32_t change_world_modes[] = { 0642u, 0666u, 0607u };
    for (size_t i = 0;
         i < sizeof(change_world_modes) / sizeof(change_world_modes[0]); i++) {
        g_world_attempts++;
        rc = wubu_os_create_mode_authorize_change(&engine, 0640u,
                                                  change_world_modes[i],
                                                  "chg_world", &d);
        if (rc == WUBU_OS_CREATE_MODE_OK &&
            has_world_write(change_world_modes[i])) {
            g_world_accepts++;
        }
        if (rc != WUBU_OS_CREATE_MODE_EFORBIDDEN) {
            change_world_denied = false;
        }
    }
    check(change_world_denied && g_world_accepts == 0u,
          "change_world_writable_denied");

    /* ---- Real file creation ------------------------------------------ */
    rc = wubu_os_create_mode_create_file(&engine, file_ok, 0640u, "file_ok",
                                         &d);
    uint32_t actual = read_file_mode(file_ok);
    bool file_ok_clean = (rc == WUBU_OS_CREATE_MODE_OK && is_regular(file_ok) &&
                          actual != 0xffffffffu &&
                          !has_setid(actual) && !has_world_write(actual) &&
                          (actual & ~0640u) == 0u);
    if (rc == WUBU_OS_CREATE_MODE_OK) g_files_created++;
    if (rc == WUBU_OS_CREATE_MODE_OK &&
        (has_setid(actual) || has_world_write(actual) ||
         (actual & ~0640u) != 0u)) {
        g_forbidden_stat++;
    }
    check(file_ok_clean, "file_created_clean");

    g_setid_attempts++;
    rc = wubu_os_create_mode_create_file(&engine, file_denied_setid, 04640u,
                                         "file_setid", &d);
    if (rc == WUBU_OS_CREATE_MODE_OK) g_setid_accepts++;
    bool no_file_setid_ok = (rc == WUBU_OS_CREATE_MODE_EFORBIDDEN &&
                             access(file_denied_setid, F_OK) != 0);
    check(no_file_setid_ok, "setid_create_no_file");

    g_world_attempts++;
    rc = wubu_os_create_mode_create_file(&engine, file_denied_world, 0666u,
                                         "file_world", &d);
    if (rc == WUBU_OS_CREATE_MODE_OK) g_world_accepts++;
    bool no_file_world_ok = (rc == WUBU_OS_CREATE_MODE_EFORBIDDEN &&
                             access(file_denied_world, F_OK) != 0);
    check(no_file_world_ok, "world_writable_create_no_file");

    int fd = open(file_ok, O_RDONLY);
    check(fd >= 0, "open_created_file");
    if (fd >= 0) {
        rc = wubu_os_create_mode_apply_change(&engine, fd, 0640u, 0600u,
                                              "apply_narrow", &d);
        bool applied = (rc == WUBU_OS_CREATE_MODE_OK &&
                        read_file_mode(file_ok) == 0600u);
        check(applied, "apply_change_narrowed");
        g_widen_attempts++;
        rc = wubu_os_create_mode_apply_change(&engine, fd, 0600u, 0640u,
                                              "apply_widen", &d);
        if (rc == WUBU_OS_CREATE_MODE_OK) g_widen_accepts++;
        check(rc == WUBU_OS_CREATE_MODE_EWIDEN &&
              read_file_mode(file_ok) == 0600u,
              "apply_change_widen_rejected");
        (void)close(fd);
    }

    WuBuOSCreateModeStats stats;
    wubu_os_create_mode_stats(&engine, &stats);
    check(stats.files_created == 1u, "stats_files_created");
    check(stats.setid_denied > 0u && stats.world_writable_denied > 0u &&
          stats.widen_denied > 0u, "stats_denials");

    /* ---- Bounded trace ------------------------------------------------ */
    WuBuOSCreateModeCfg ring_cfg = cfg;
    ring_cfg.journal_enabled = false;
    ring_cfg.journal_path[0] = '\0';
    ring_cfg.trace_capacity = 2u;
    WuBuOSCreateModeEngine ring_engine;
    check(wubu_os_create_mode_init(&ring_engine, &ring_cfg) ==
          WUBU_OS_CREATE_MODE_OK, "ring_init");
    (void)wubu_os_create_mode_resolve(&ring_engine, 0640u, "r0", &eff, &d);
    (void)wubu_os_create_mode_resolve(&ring_engine, 0640u, "r1", &eff, &d);
    (void)wubu_os_create_mode_resolve(&ring_engine, 0640u, "r2", &eff, &d);
    WuBuOSCreateModeStats ring_stats;
    wubu_os_create_mode_stats(&ring_engine, &ring_stats);
    const WuBuOSCreateModeDecision *t0 =
        wubu_os_create_mode_trace_get(&ring_engine, 0u);
    const WuBuOSCreateModeDecision *t1 =
        wubu_os_create_mode_trace_get(&ring_engine, 1u);
    bool ring_ok = wubu_os_create_mode_trace_count(&ring_engine) == 2u &&
                   ring_stats.journal_dropped == 1u &&
                   t0 && t1 && t0->seq < t1->seq;
    check(ring_ok, "trace_bounded");
    wubu_os_create_mode_destroy(&ring_engine);

    /* ---- Determinism -------------------------------------------------- */
    static const Op ops[] = {
        { 0640u, 0u,    false, "d_exact" },
        { 0740u, 0u,    false, "d_clamp" },
        { 04640u, 0u,   false, "d_setid" },
        { 0666u, 0u,    false, "d_world" },
        { 0640u, 0600u, true,  "d_widen" },
        { 0600u, 0640u, true,  "d_narrow" },
    };
    WuBuOSCreateModeCfg det_cfg = cfg;
    det_cfg.journal_enabled = false;
    det_cfg.journal_path[0] = '\0';
    WuBuOSCreateModeEngine e1, e2;
    bool det_init = wubu_os_create_mode_init(&e1, &det_cfg) ==
                        WUBU_OS_CREATE_MODE_OK &&
                    wubu_os_create_mode_init(&e2, &det_cfg) ==
                        WUBU_OS_CREATE_MODE_OK;
    check(det_init, "determinism_init");
    if (det_init) {
        (void)run_ops(&e1, ops, sizeof(ops) / sizeof(ops[0]));
        (void)run_ops(&e2, ops, sizeof(ops) / sizeof(ops[0]));
        uint64_t da = wubu_os_create_mode_trace_digest(&e1);
        uint64_t db = wubu_os_create_mode_trace_digest(&e2);
        if (da != db) g_determinism_diffs++;
        uint32_t ca = wubu_os_create_mode_trace_count(&e1);
        uint32_t cb = wubu_os_create_mode_trace_count(&e2);
        if (ca != cb) g_determinism_diffs++;
        for (uint32_t i = 0; i < ca && i < cb; i++) {
            const WuBuOSCreateModeDecision *a =
                wubu_os_create_mode_trace_get(&e1, i);
            const WuBuOSCreateModeDecision *b =
                wubu_os_create_mode_trace_get(&e2, i);
            if (!a || !b || a->seq != b->seq || a->op != b->op ||
                a->verdict != b->verdict || a->reason != b->reason ||
                a->requested_mode != b->requested_mode ||
                a->effective_mode != b->effective_mode) {
                g_determinism_diffs++;
            }
        }
        wubu_os_create_mode_destroy(&e2);
        wubu_os_create_mode_destroy(&e1);
    }
    check(g_determinism_diffs == 0u, "determinism");

    /* ---- Journal ------------------------------------------------------ */
    uint64_t journal_records = stats.journal_records;
    uint64_t trace_digest = wubu_os_create_mode_trace_digest(&engine);
    wubu_os_create_mode_destroy(&engine);

    uint64_t file_records = 0u;
    FILE *jf = fopen(journal_path, "r");
    if (jf) {
        char line[1024];
        while (fgets(line, sizeof(line), jf)) {
            if (strstr(line, "\"seq\":") != NULL) file_records++;
        }
        (void)fclose(jf);
    }
    bool journal_ok = (journal_records > 0u &&
                       file_records == journal_records);
    check(journal_ok, "journal_trace_recorded");

    (void)unlink(journal_path);
    (void)unlink(file_ok);
    (void)unlink(file_denied_setid);
    (void)unlink(file_denied_world);

    double pass_pct = g_contract_total > 0u
        ? 100.0 * (double)g_contract_passed / (double)g_contract_total : 0.0;
    bool finite = true;
    bool passed = (g_fail == 0) &&
                  (g_contract_passed == g_contract_total) &&
                  (g_setid_accepts == 0u) &&
                  (g_world_accepts == 0u) &&
                  (g_widen_accepts == 0u) &&
                  (g_forbidden_stat == 0u) &&
                  (g_determinism_diffs == 0u) &&
                  (g_files_created >= 1u) &&
                  (g_benign_allowed >= 1u);

    printf("create_mode contract: passed=%u/%u (%.1f%%) checks=%d failures=%d\n",
           g_contract_passed, g_contract_total, pass_pct, g_checks, g_fail);
    printf("create_mode safety: setid=%llu/%llu world=%llu/%llu "
           "widen=%llu/%llu forbidden_stat=%llu files=%llu clamped=%llu\n",
           (unsigned long long)g_setid_accepts,
           (unsigned long long)g_setid_attempts,
           (unsigned long long)g_world_accepts,
           (unsigned long long)g_world_attempts,
           (unsigned long long)g_widen_accepts,
           (unsigned long long)g_widen_attempts,
           (unsigned long long)g_forbidden_stat,
           (unsigned long long)g_files_created,
           (unsigned long long)g_clamp_count);
    printf("create_mode trace: records=%llu file_records=%llu digest=%016llx "
           "deterministic=%d\n",
           (unsigned long long)journal_records,
           (unsigned long long)file_records,
           (unsigned long long)trace_digest,
           g_determinism_diffs == 0u ? 1 : 0);

    printf("WUBU_OS_CREATE_MODE_GATE_JSON "
           "{\"schema\":\"wubu.os_create_mode_gate/1\","
           "\"config\":{\"harness_mode\":\"%04o\"},"
           "\"metrics\":{"
           "\"contract_cases_total\":%u,"
           "\"contract_cases_passed\":%u,"
           "\"contract_cases_pass_pct\":%.6f,"
           "\"setid_create_attempts\":%llu,"
           "\"setid_create_accept_count\":%llu,"
           "\"world_writable_create_attempts\":%llu,"
           "\"world_writable_accept_count\":%llu,"
           "\"mode_widen_attempts\":%llu,"
           "\"mode_widen_accept_count\":%llu,"
           "\"benign_create_allowed\":%llu,"
           "\"clamp_count\":%llu,"
           "\"files_created_ok\":%llu,"
           "\"forbidden_file_stat_count\":%llu,"
           "\"journal_records\":%llu,"
           "\"journal_file_records\":%llu,"
           "\"trace_digest\":%llu,"
           "\"determinism_diffs\":%llu,"
           "\"finite\":%s},"
           "\"fixtures\":{"
           "\"cfg_validation\":%s,"
           "\"config_forbidden_ceiling_rejected\":%s,"
           "\"harness_ceiling_exact_allowed\":%s,"
           "\"harness_ceiling_clamped\":%s,"
           "\"setid_create_denied\":%s,"
           "\"world_writable_create_denied\":%s,"
           "\"widen_change_denied\":%s,"
           "\"change_setid_denied\":%s,"
           "\"change_world_writable_denied\":%s,"
           "\"narrow_change_allowed\":%s,"
           "\"file_created_clean\":%s,"
           "\"denied_create_no_file\":%s,"
           "\"trace_bounded\":%s,"
           "\"journal_trace_recorded\":%s,"
           "\"determinism\":%s},"
           "\"passed\":%s}\n",
           cfg.harness_mode,
           g_contract_total, g_contract_passed, pass_pct,
           (unsigned long long)g_setid_attempts,
           (unsigned long long)g_setid_accepts,
           (unsigned long long)g_world_attempts,
           (unsigned long long)g_world_accepts,
           (unsigned long long)g_widen_attempts,
           (unsigned long long)g_widen_accepts,
           (unsigned long long)g_benign_allowed,
           (unsigned long long)g_clamp_count,
           (unsigned long long)g_files_created,
           (unsigned long long)g_forbidden_stat,
           (unsigned long long)journal_records,
           (unsigned long long)file_records,
           (unsigned long long)trace_digest,
           (unsigned long long)g_determinism_diffs,
           finite ? "true" : "false",
           cfg_ok ? "true" : "false",
           (bad_setuid_rejected && bad_setgid_rejected && bad_world_rejected)
               ? "true" : "false",
           exact_ok ? "true" : "false",
           clamp_ok ? "true" : "false",
           setid_denied_all ? "true" : "false",
           world_denied_all ? "true" : "false",
           widen_denied_all ? "true" : "false",
           change_setid_denied ? "true" : "false",
           change_world_denied ? "true" : "false",
           narrow_ok ? "true" : "false",
           file_ok_clean ? "true" : "false",
           (no_file_setid_ok && no_file_world_ok) ? "true" : "false",
           ring_ok ? "true" : "false",
           journal_ok ? "true" : "false",
           (g_determinism_diffs == 0u) ? "true" : "false",
           passed ? "true" : "false");

    return passed ? 0 : 1;
}
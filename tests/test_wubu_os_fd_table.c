/*
 * test_wubu_os_fd_table.c -- Contract tests for the WuBuOS per-task open-file
 * descriptor table.
 *
 * Covers config knobs, per-task caps, global description capacity, reference
 * counted dup/close, fail-closed unknown/foreign/double close rejection, task
 * teardown, bounded decision traces, and deterministic replay.
 *
 * Emits a WUBU_OS_FD_TABLE_GATE_JSON report consumed by
 * scripts/wubu_os_fd_table_gate.py.
 */
#include "wubu_os_fd_table.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static uint64_t g_contract_cases = 0u;
static uint64_t g_contract_cases_passed = 0u;
static uint64_t g_failures = 0u;

static uint64_t g_cap_overflow_accept = 0u;
static uint64_t g_foreign_close_accept = 0u;
static uint64_t g_double_close_accept = 0u;
static uint64_t g_unknown_close_accept = 0u;
static uint64_t g_replay_mismatches = 0u;
static uint64_t g_open_allowed = 0u;
static uint64_t g_open_cap_denied = 0u;
static uint64_t g_dup_allowed = 0u;
static uint64_t g_close_allowed = 0u;
static uint64_t g_trace_records = 0u;

static bool g_opens_within_cap = false;
static bool g_cap_overflow_denied = false;
static bool g_double_close_denied = false;
static bool g_foreign_close_denied = false;
static bool g_refcount_tracking = false;
static bool g_deterministic_replay = false;
static bool g_bounds_fail_closed = false;
static bool g_trace_bounded = false;

#define CONTRACT(cond, fmt, ...) do { \
    g_contract_cases++; \
    if (cond) { \
        g_contract_cases_passed++; \
    } else { \
        g_failures++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void base_config(WuBuOSFdTableCfg *cfg, uint32_t max_tasks,
                        uint32_t max_open_files, uint32_t max_task_fd_cap,
                        uint32_t trace_capacity)
{
    wubu_os_fd_table_default_config(cfg);
    cfg->max_tasks = max_tasks;
    cfg->max_open_files = max_open_files;
    cfg->max_task_fd_cap = max_task_fd_cap;
    cfg->trace_capacity = trace_capacity;
    cfg->token_origin = 100u;
}

static void absorb_stats(const WuBuOSFdTableStats *stats)
{
    g_cap_overflow_accept += stats->cap_overflow_accept_count;
    g_foreign_close_accept += stats->foreign_close_accept_count;
    g_double_close_accept += stats->double_close_accept_count;
    g_open_allowed += stats->open_allowed;
    g_open_cap_denied += stats->open_cap_denied;
    g_dup_allowed += stats->dup_allowed;
    g_close_allowed += stats->close_allowed;
    g_trace_records += stats->trace_records;
}

static void test_config(void)
{
    WuBuOSFdTableCfg cfg;
    wubu_os_fd_table_default_config(&cfg);
    CONTRACT(wubu_os_fd_table_validate_config(&cfg) == WUBU_OS_FD_OK,
             "default config valid");
    CONTRACT(wubu_os_fd_table_validate_config(NULL) == WUBU_OS_FD_EINVAL,
             "NULL config rejected");

    WuBuOSFdTableCfg bad = cfg;
    bad.max_tasks = 0u;
    CONTRACT(wubu_os_fd_table_validate_config(&bad) == WUBU_OS_FD_EINVAL,
             "zero max_tasks rejected");
    bad = cfg;
    bad.max_open_files = 0u;
    CONTRACT(wubu_os_fd_table_validate_config(&bad) == WUBU_OS_FD_EINVAL,
             "zero max_open_files rejected");
    bad = cfg;
    bad.max_task_fd_cap = 0u;
    CONTRACT(wubu_os_fd_table_validate_config(&bad) == WUBU_OS_FD_EINVAL,
             "zero max_task_fd_cap rejected");
    bad = cfg;
    bad.trace_capacity = 0u;
    CONTRACT(wubu_os_fd_table_validate_config(&bad) == WUBU_OS_FD_EINVAL,
             "zero trace_capacity rejected");
    bad = cfg;
    bad.token_origin = 0u;
    CONTRACT(wubu_os_fd_table_validate_config(&bad) == WUBU_OS_FD_EINVAL,
             "zero token_origin rejected");

    WuBuOSFdTable table;
    base_config(&cfg, 3u, 5u, 2u, 7u);
    cfg.token_origin = 1000u;
    CONTRACT(wubu_os_fd_table_init(&table, &cfg) == WUBU_OS_FD_OK,
             "custom config initializes");
    wubu_os_fd_table_destroy(&table);
    CONTRACT(wubu_os_fd_table_init(NULL, &cfg) == WUBU_OS_FD_EINVAL,
             "NULL table init rejected");
}

static void test_cap_and_refcount(void)
{
    WuBuOSFdTableCfg cfg;
    base_config(&cfg, 4u, 8u, 4u, 128u);
    cfg.token_origin = 7u;
    WuBuOSFdTable table;
    CONTRACT(wubu_os_fd_table_init(&table, &cfg) == WUBU_OS_FD_OK,
             "cap table init");

    uint32_t task_a = UINT32_MAX;
    uint32_t task_b = UINT32_MAX;
    CONTRACT(wubu_os_fd_table_add_task(&table, "task-a", 2u, &task_a) ==
             WUBU_OS_FD_OK, "task-a registered");
    CONTRACT(wubu_os_fd_table_add_task(&table, "task-b", 2u, &task_b) ==
             WUBU_OS_FD_OK, "task-b registered");
    uint32_t duplicate = 0u;
    CONTRACT(wubu_os_fd_table_add_task(&table, "task-a", 2u, &duplicate) ==
             WUBU_OS_FD_EEXIST, "duplicate task id rejected");
    CONTRACT(wubu_os_fd_table_add_task(&table, "task-c", 0u, &duplicate) ==
             WUBU_OS_FD_EINVAL, "zero task cap rejected");
    CONTRACT(wubu_os_fd_table_add_task(&table, "task-c", 5u, &duplicate) ==
             WUBU_OS_FD_EINVAL, "task cap above max_task_fd_cap rejected");
    uint32_t cap = 0u;
    CONTRACT(wubu_os_fd_table_task_cap(&table, task_a, &cap) == WUBU_OS_FD_OK &&
             cap == 2u, "task cap readable");

    uint64_t fd0 = 0u, fd1 = 0u, fd2 = 0u;
    CONTRACT(wubu_os_fd_table_open(&table, task_a, 101u, 3u, &fd0) ==
             WUBU_OS_FD_OK, "first open within cap succeeds");
    CONTRACT(wubu_os_fd_table_open(&table, task_a, 102u, 1u, &fd1) ==
             WUBU_OS_FD_OK, "second open within cap succeeds");
    CONTRACT(fd0 != fd1 && fd0 == 7u && fd1 == 8u,
             "descriptor tokens are unique and config-origin based");
    uint32_t active = 0u;
    CONTRACT(wubu_os_fd_table_task_active(&table, task_a, &active) ==
             WUBU_OS_FD_OK && active == 2u, "task active count equals cap");
    WuBuOSFdInfo info;
    CONTRACT(wubu_os_fd_table_get(&table, task_a, fd0, &info) ==
             WUBU_OS_FD_OK && info.refcount == 1u && info.object == 101u,
             "open description refcount starts at one");
    g_opens_within_cap = (fd0 != 0u && fd1 != 0u && active == 2u);

    int cap_rc = wubu_os_fd_table_open(&table, task_a, 103u, 1u, &fd2);
    CONTRACT(cap_rc == WUBU_OS_FD_ECAP, "open past cap denied");
    CONTRACT(fd2 == 0u, "denied open returns no token");
    WuBuOSFdTableStats stats;
    wubu_os_fd_table_stats(&table, &stats);
    CONTRACT(stats.cap_overflow_accept_count == 0u,
             "cap overflow accept count is zero");
    CONTRACT(stats.open_cap_denied == 1u, "cap denial counted");
    g_cap_overflow_denied = (cap_rc == WUBU_OS_FD_ECAP &&
                             stats.cap_overflow_accept_count == 0u &&
                             stats.open_cap_denied == 1u);

    uint64_t dup_denied = 0u;
    CONTRACT(wubu_os_fd_table_dup(&table, task_a, fd0, &dup_denied) ==
             WUBU_OS_FD_ECAP, "dup past cap denied");
    CONTRACT(dup_denied == 0u, "denied dup returns no token");

    uint64_t unknown = 0u;
    CONTRACT(wubu_os_fd_table_close(&table, task_a, 9999u) ==
             WUBU_OS_FD_EUNKNOWN, "unknown close denied");
    CONTRACT(wubu_os_fd_table_close(&table, task_a, unknown) ==
             WUBU_OS_FD_EUNKNOWN, "zero token close denied");

    CONTRACT(wubu_os_fd_table_close(&table, task_a, fd0) == WUBU_OS_FD_OK,
             "close within cap succeeds");
    CONTRACT(wubu_os_fd_table_task_active(&table, task_a, &active) ==
             WUBU_OS_FD_OK && active == 1u, "close decrements active count");
    int double_rc = wubu_os_fd_table_close(&table, task_a, fd0);
    CONTRACT(double_rc == WUBU_OS_FD_ECLOSED, "double close denied");
    wubu_os_fd_table_stats(&table, &stats);
    CONTRACT(stats.double_close_accept_count == 0u,
             "double close accept count is zero");
    CONTRACT(stats.close_double_denied == 1u, "double close denial counted");
    g_double_close_denied = (double_rc == WUBU_OS_FD_ECLOSED &&
                             stats.double_close_accept_count == 0u &&
                             stats.close_double_denied == 1u);

    uint64_t reopened = 0u;
    CONTRACT(wubu_os_fd_table_open(&table, task_a, 104u, 2u, &reopened) ==
             WUBU_OS_FD_OK, "slot reuse after close succeeds");
    CONTRACT(wubu_os_fd_table_close(&table, task_a, fd1) == WUBU_OS_FD_OK,
             "closing the remaining original descriptor succeeds");
    uint64_t dup_fd = 0u;
    CONTRACT(wubu_os_fd_table_dup(&table, task_a, reopened, &dup_fd) ==
             WUBU_OS_FD_OK, "dup of live descriptor succeeds");
    CONTRACT(wubu_os_fd_table_get(&table, task_a, reopened, &info) ==
             WUBU_OS_FD_OK && info.refcount == 2u,
             "dup increments open-file refcount");
    CONTRACT(wubu_os_fd_table_close(&table, task_a, reopened) == WUBU_OS_FD_OK,
             "closing one duplicate succeeds");
    CONTRACT(wubu_os_fd_table_get(&table, task_a, dup_fd, &info) ==
             WUBU_OS_FD_OK && info.refcount == 1u,
             "remaining descriptor keeps description alive");
    CONTRACT(wubu_os_fd_table_close(&table, task_a, dup_fd) == WUBU_OS_FD_OK,
             "closing final duplicate succeeds");
    g_refcount_tracking = true;
    wubu_os_fd_table_stats(&table, &stats);
    g_refcount_tracking = g_refcount_tracking && stats.peak_refcount == 2u &&
                          stats.active_descriptors == 0u &&
                          stats.active_open_files == 0u;
    absorb_stats(&stats);
    wubu_os_fd_table_destroy(&table);
}

static void test_foreign_close(void)
{
    WuBuOSFdTableCfg cfg;
    base_config(&cfg, 4u, 8u, 2u, 64u);
    WuBuOSFdTable table;
    CONTRACT(wubu_os_fd_table_init(&table, &cfg) == WUBU_OS_FD_OK,
             "foreign-close table init");
    uint32_t task_a = 0u, task_b = 0u;
    CONTRACT(wubu_os_fd_table_add_task(&table, "task-a", 2u, &task_a) ==
             WUBU_OS_FD_OK, "foreign task-a registered");
    CONTRACT(wubu_os_fd_table_add_task(&table, "task-b", 2u, &task_b) ==
             WUBU_OS_FD_OK, "foreign task-b registered");

    uint64_t fd_a = 0u;
    CONTRACT(wubu_os_fd_table_open(&table, task_a, 501u, 1u, &fd_a) ==
             WUBU_OS_FD_OK, "task-a open succeeds");
    int foreign_rc = wubu_os_fd_table_close(&table, task_b, fd_a);
    CONTRACT(foreign_rc == WUBU_OS_FD_EFOREIGN,
             "foreign descriptor close denied");
    WuBuOSFdInfo info;
    CONTRACT(wubu_os_fd_table_get(&table, task_a, fd_a, &info) ==
             WUBU_OS_FD_OK && info.refcount == 1u,
             "denied foreign close leaves owner descriptor intact");
    uint64_t foreign_dup = 0u;
    CONTRACT(wubu_os_fd_table_dup(&table, task_b, fd_a, &foreign_dup) ==
             WUBU_OS_FD_EFOREIGN, "foreign descriptor dup denied");

    WuBuOSFdTableStats stats;
    wubu_os_fd_table_stats(&table, &stats);
    CONTRACT(stats.foreign_close_accept_count == 0u,
             "foreign close accept count is zero");
    CONTRACT(stats.close_foreign_denied == 1u, "foreign close denial counted");
    g_foreign_close_denied = (foreign_rc == WUBU_OS_FD_EFOREIGN &&
                              stats.foreign_close_accept_count == 0u &&
                              stats.close_foreign_denied == 1u);

    uint64_t fd_b = 0u;
    CONTRACT(wubu_os_fd_table_open(&table, task_b, 502u, 1u, &fd_b) ==
             WUBU_OS_FD_OK, "task-b own open succeeds");
    CONTRACT(wubu_os_fd_table_close(&table, task_b, fd_b) == WUBU_OS_FD_OK,
             "task-b closes its own descriptor");
    CONTRACT(wubu_os_fd_table_close(&table, task_a, fd_a) == WUBU_OS_FD_OK,
             "task-a closes its descriptor");
    CONTRACT(wubu_os_fd_table_close(&table, task_b, fd_a) ==
             WUBU_OS_FD_ECLOSED, "close of retired foreign token denied");
    wubu_os_fd_table_stats(&table, &stats);
    absorb_stats(&stats);
    wubu_os_fd_table_destroy(&table);
}

static void test_global_full_and_task_lifecycle(void)
{
    WuBuOSFdTableCfg cfg;
    base_config(&cfg, 2u, 2u, 4u, 128u);
    WuBuOSFdTable table;
    CONTRACT(wubu_os_fd_table_init(&table, &cfg) == WUBU_OS_FD_OK,
             "full-table init");
    uint32_t task_a = 0u, task_b = 0u;
    CONTRACT(wubu_os_fd_table_add_task(&table, "task-a", 3u, &task_a) ==
             WUBU_OS_FD_OK, "full task-a registered");
    CONTRACT(wubu_os_fd_table_add_task(&table, "task-b", 3u, &task_b) ==
             WUBU_OS_FD_OK, "full task-b registered");

    uint64_t a0 = 0u, a1 = 0u, a2 = 0u, b0 = 0u;
    CONTRACT(wubu_os_fd_table_open(&table, task_a, 1u, 0u, &a0) ==
             WUBU_OS_FD_OK, "global slot one opened");
    CONTRACT(wubu_os_fd_table_open(&table, task_a, 2u, 0u, &a1) ==
             WUBU_OS_FD_OK, "global slot two opened");
    int full_rc = wubu_os_fd_table_open(&table, task_a, 3u, 0u, &a2);
    CONTRACT(full_rc == WUBU_OS_FD_EFULL,
             "open past global open-file capacity denied");
    CONTRACT(wubu_os_fd_table_open(&table, task_b, 4u, 0u, &b0) ==
             WUBU_OS_FD_EFULL, "other task also denied while global table full");

    CONTRACT(wubu_os_fd_table_close(&table, task_a, a0) == WUBU_OS_FD_OK,
             "closing a global slot succeeds");
    CONTRACT(wubu_os_fd_table_open(&table, task_b, 5u, 0u, &b0) ==
             WUBU_OS_FD_OK, "freed global slot reused by another task");

    WuBuOSFdTableStats stats;
    wubu_os_fd_table_stats(&table, &stats);
    CONTRACT(stats.open_full_denied == 2u, "global full denials counted");
    CONTRACT(stats.active_open_files == 2u, "two open descriptions active");

    CONTRACT(wubu_os_fd_table_release_task(&table, task_a) == WUBU_OS_FD_OK,
             "task-a released");
    CONTRACT(wubu_os_fd_table_close(&table, task_a, a1) == WUBU_OS_FD_ETASK,
             "close on released task denied");
    CONTRACT(wubu_os_fd_table_release_task(&table, task_b) == WUBU_OS_FD_OK,
             "task-b released");
    wubu_os_fd_table_stats(&table, &stats);
    CONTRACT(stats.active_descriptors == 0u && stats.active_open_files == 0u &&
             stats.live_tasks == 0u, "task teardown releases all references");
    absorb_stats(&stats);
    wubu_os_fd_table_destroy(&table);
}

static void scripted_sequence(WuBuOSFdTable *table,
                              uint32_t *out_task_a,
                              uint32_t *out_task_b,
                              uint64_t *out_trace_count)
{
    uint32_t task_a = 0u, task_b = 0u;
    wubu_os_fd_table_add_task(table, "trace-a", 3u, &task_a);
    wubu_os_fd_table_add_task(table, "trace-b", 1u, &task_b);
    uint64_t a0 = 0u, a1 = 0u, b0 = 0u, b1 = 0u, unknown = 0u;
    wubu_os_fd_table_open(table, task_a, 11u, 1u, &a0);
    wubu_os_fd_table_open(table, task_b, 12u, 1u, &b0);
    wubu_os_fd_table_open(table, task_b, 13u, 1u, &b1);
    wubu_os_fd_table_close(table, task_b, a0);
    wubu_os_fd_table_close(table, task_a, a0);
    wubu_os_fd_table_close(table, task_a, a0);
    wubu_os_fd_table_close(table, task_a, 77777u);
    wubu_os_fd_table_open(table, task_a, 14u, 1u, &a1);
    wubu_os_fd_table_dup(table, task_a, a1, &unknown);
    wubu_os_fd_table_close(table, task_a, unknown);
    *out_task_a = task_a;
    *out_task_b = task_b;
    *out_trace_count = (uint64_t)wubu_os_fd_table_trace_count(table);
}

static void test_trace_and_replay(void)
{
    WuBuOSFdTableCfg cfg;
    base_config(&cfg, 3u, 6u, 3u, 64u);
    WuBuOSFdTable first;
    WuBuOSFdTable second;
    CONTRACT(wubu_os_fd_table_init(&first, &cfg) == WUBU_OS_FD_OK,
             "first replay table init");
    CONTRACT(wubu_os_fd_table_init(&second, &cfg) == WUBU_OS_FD_OK,
             "second replay table init");

    uint32_t task_a1 = 0u, task_b1 = 0u, task_a2 = 0u, task_b2 = 0u;
    uint64_t trace_count1 = 0u, trace_count2 = 0u;
    scripted_sequence(&first, &task_a1, &task_b1, &trace_count1);
    scripted_sequence(&second, &task_a2, &task_b2, &trace_count2);
    CONTRACT(task_a1 == task_a2 && task_b1 == task_b2,
             "task indices deterministic across runs");
    CONTRACT(trace_count1 == trace_count2 && trace_count1 >= 10u,
             "trace length deterministic across runs");

    uint64_t digest1 = 0u, digest2 = 0u;
    CONTRACT(wubu_os_fd_table_trace_digest(&first, &digest1) == WUBU_OS_FD_OK,
             "first trace digest computed");
    CONTRACT(wubu_os_fd_table_trace_digest(&second, &digest2) == WUBU_OS_FD_OK,
             "second trace digest computed");
    CONTRACT(digest1 == digest2 && digest1 != 0u,
             "identical operation sequences yield identical trace digests");

    bool records_match = trace_count1 == trace_count2;
    for (size_t i = 0u; i < wubu_os_fd_table_trace_count(&first) && records_match;
         i++) {
        WuBuOSFdTraceRecord r1, r2;
        if (wubu_os_fd_table_trace_get(&first, i, &r1) != WUBU_OS_FD_OK ||
            wubu_os_fd_table_trace_get(&second, i, &r2) != WUBU_OS_FD_OK ||
            memcmp(&r1, &r2, sizeof(r1)) != 0) {
            records_match = false;
        }
    }
    CONTRACT(records_match, "trace records match deterministically");

    WuBuOSFdReplayReport replay1, replay2;
    int rr1 = wubu_os_fd_table_trace_replay(&first, &replay1);
    int rr2 = wubu_os_fd_table_trace_replay(&second, &replay2);
    CONTRACT(rr1 == WUBU_OS_FD_OK && rr2 == WUBU_OS_FD_OK,
             "trace replay passes on both tables");
    CONTRACT(replay1.ok && replay1.seq_contiguous &&
             replay1.allowed_reason_consistent && replay1.digest_matches,
             "replay report validates sequence, reasons, and digest");
    CONTRACT(replay1.records == trace_count1 &&
             replay1.digest == digest1 && replay2.digest == digest1,
             "replay digest matches direct digest");
    CONTRACT(replay1.cap_denied >= 1u && replay1.foreign_denied >= 1u &&
             replay1.double_close_denied >= 1u &&
             replay1.unknown_denied >= 1u,
             "replay records cap, foreign, double-close, and unknown denials");
    g_deterministic_replay = (digest1 == digest2 && records_match && rr1 == 0 &&
                              rr2 == 0 && replay1.ok && replay2.ok);
    if (!g_deterministic_replay) g_replay_mismatches++;

    WuBuOSFdTableStats stats1, stats2;
    wubu_os_fd_table_stats(&first, &stats1);
    wubu_os_fd_table_stats(&second, &stats2);
    CONTRACT(stats1.opens == stats2.opens && stats1.closes == stats2.closes &&
             stats1.dups == stats2.dups && stats1.peak_refcount == 2u,
             "counters and peak refcount deterministic across runs");
    absorb_stats(&stats1);

    WuBuOSFdTableCfg bounded_cfg;
    base_config(&bounded_cfg, 2u, 4u, 4u, 3u);
    WuBuOSFdTable bounded;
    CONTRACT(wubu_os_fd_table_init(&bounded, &bounded_cfg) == WUBU_OS_FD_OK,
             "bounded trace table init");
    uint32_t task = 0u;
    CONTRACT(wubu_os_fd_table_add_task(&bounded, "bounded", 4u, &task) ==
             WUBU_OS_FD_OK, "bounded task registered");
    uint64_t first_fd = 0u;
    bool enforcement_ok = true;
    for (uint32_t i = 0u; i < 8u; i++) {
        uint64_t fd = 0u;
        if (wubu_os_fd_table_open(&bounded, task, (uint64_t)i, 0u, &fd) !=
            WUBU_OS_FD_OK) {
            enforcement_ok = false;
            break;
        }
        if (i == 0u) first_fd = fd;
        if (wubu_os_fd_table_close(&bounded, task, fd) != WUBU_OS_FD_OK) {
            enforcement_ok = false;
            break;
        }
    }
    WuBuOSFdTableStats bounded_stats;
    wubu_os_fd_table_stats(&bounded, &bounded_stats);
    CONTRACT(enforcement_ok && first_fd != 0u,
             "enforcement continues after trace capacity is exhausted");
    CONTRACT(bounded_stats.trace_records == 3u &&
             bounded_stats.trace_dropped > 0u,
             "trace is bounded and dropped records are counted");
    g_trace_bounded = (enforcement_ok && bounded_stats.trace_records == 3u &&
                       bounded_stats.trace_dropped > 0u);
    absorb_stats(&bounded_stats);
    wubu_os_fd_table_destroy(&bounded);
    wubu_os_fd_table_destroy(&first);
    wubu_os_fd_table_destroy(&second);
}

static void test_bounds_and_invalid(void)
{
    WuBuOSFdTableCfg cfg;
    base_config(&cfg, 2u, 2u, 2u, 8u);
    cfg.token_origin = UINT64_MAX;
    WuBuOSFdTable table;
    CONTRACT(wubu_os_fd_table_init(&table, &cfg) == WUBU_OS_FD_OK,
             "token-bound table init");
    uint32_t task = 0u;
    CONTRACT(wubu_os_fd_table_add_task(&table, "bounds", 2u, &task) ==
             WUBU_OS_FD_OK, "bounds task registered");
    uint64_t last_token = 0u, overflow_token = 0u;
    int first_rc = wubu_os_fd_table_open(&table, task, 1u, 0u, &last_token);
    int second_rc = wubu_os_fd_table_open(&table, task, 2u, 0u, &overflow_token);
    CONTRACT(first_rc == WUBU_OS_FD_OK && last_token == UINT64_MAX,
             "final token is issued before exhaustion");
    CONTRACT(second_rc == WUBU_OS_FD_EBOUND && overflow_token == 0u,
             "token exhaustion fails closed");
    uint32_t active = 0u;
    CONTRACT(wubu_os_fd_table_task_active(&table, task, &active) ==
             WUBU_OS_FD_OK && active == 1u,
             "failed token allocation consumes no descriptor slot");
    CONTRACT(wubu_os_fd_table_open(NULL, task, 1u, 0u, &overflow_token) ==
             WUBU_OS_FD_EINVAL, "NULL table open rejected");
    CONTRACT(wubu_os_fd_table_close(NULL, task, 1u) == WUBU_OS_FD_EINVAL,
             "NULL table close rejected");
    CONTRACT(wubu_os_fd_table_open(&table, task, 1u, 0u, NULL) ==
             WUBU_OS_FD_EINVAL, "NULL out_fd rejected");
    CONTRACT(wubu_os_fd_table_get(&table, task, last_token, NULL) ==
             WUBU_OS_FD_EINVAL, "NULL info rejected");
    WuBuOSFdReplayReport replay;
    CONTRACT(wubu_os_fd_table_trace_replay(NULL, &replay) == WUBU_OS_FD_EINVAL,
             "NULL table replay rejected");
    g_bounds_fail_closed = (second_rc == WUBU_OS_FD_EBOUND &&
                            overflow_token == 0u && active == 1u);
    WuBuOSFdTableStats stats;
    wubu_os_fd_table_stats(&table, &stats);
    absorb_stats(&stats);
    wubu_os_fd_table_destroy(&table);
}

static void test_perf(double *out_mean_us, double *out_max_us)
{
    WuBuOSFdTableCfg cfg;
    base_config(&cfg, 2u, 4u, 4u, 4096u);
    WuBuOSFdTable table;
    CONTRACT(wubu_os_fd_table_init(&table, &cfg) == WUBU_OS_FD_OK,
             "perf table init");
    uint32_t task = 0u;
    CONTRACT(wubu_os_fd_table_add_task(&table, "perf", 4u, &task) ==
             WUBU_OS_FD_OK, "perf task registered");

    const uint32_t iterations = 512u;
    uint64_t total_ns = 0u;
    uint64_t max_ns = 0u;
    bool ok = true;
    for (uint32_t i = 0u; i < iterations; i++) {
        uint64_t start = now_ns();
        uint64_t fd = 0u;
        int rc = wubu_os_fd_table_open(&table, task, (uint64_t)i, 0u, &fd);
        uint64_t elapsed = now_ns() - start;
        total_ns += elapsed;
        if (elapsed > max_ns) max_ns = elapsed;
        if (rc != WUBU_OS_FD_OK) { ok = false; break; }

        start = now_ns();
        uint64_t dup = 0u;
        rc = wubu_os_fd_table_dup(&table, task, fd, &dup);
        elapsed = now_ns() - start;
        total_ns += elapsed;
        if (elapsed > max_ns) max_ns = elapsed;
        if (rc != WUBU_OS_FD_OK) { ok = false; break; }

        start = now_ns();
        rc = wubu_os_fd_table_close(&table, task, dup);
        elapsed = now_ns() - start;
        total_ns += elapsed;
        if (elapsed > max_ns) max_ns = elapsed;
        if (rc != WUBU_OS_FD_OK) { ok = false; break; }

        start = now_ns();
        rc = wubu_os_fd_table_close(&table, task, fd);
        elapsed = now_ns() - start;
        total_ns += elapsed;
        if (elapsed > max_ns) max_ns = elapsed;
        if (rc != WUBU_OS_FD_OK) { ok = false; break; }
    }
    CONTRACT(ok, "perf open/dup/close loop completes");
    WuBuOSFdTableStats stats;
    wubu_os_fd_table_stats(&table, &stats);
    CONTRACT(stats.active_descriptors == 0u && stats.active_open_files == 0u,
             "perf loop leaves no live descriptors");
    absorb_stats(&stats);
    *out_mean_us = (double)total_ns / (double)(iterations * 4u) / 1000.0;
    *out_max_us = (double)max_ns / 1000.0;
    wubu_os_fd_table_destroy(&table);
}

int main(void)
{
    test_config();
    test_cap_and_refcount();
    test_foreign_close();
    test_global_full_and_task_lifecycle();
    test_trace_and_replay();
    test_bounds_and_invalid();
    double mean_op_us = 0.0;
    double max_op_us = 0.0;
    test_perf(&mean_op_us, &max_op_us);

    uint64_t replay_mismatch_count = g_replay_mismatches;
    double contract_pct = g_contract_cases == 0u ? 0.0
        : 100.0 * (double)g_contract_cases_passed / (double)g_contract_cases;
    bool finite = mean_op_us >= 0.0 && max_op_us >= 0.0 &&
                  mean_op_us < 1e9 && max_op_us < 1e9;

    printf("WUBU_OS_FD_TABLE_GATE_JSON {"
           "\"schema\":\"wubu.os_fd_table_gate\","
           "\"contract_cases_total\":%" PRIu64 ","
           "\"contract_cases_ok\":%" PRIu64 ","
           "\"contract_cases_passed\":%.6f,"
           "\"cap_overflow_accept_count\":%" PRIu64 ","
           "\"foreign_close_accept_count\":%" PRIu64 ","
           "\"double_close_accept_count\":%" PRIu64 ","
           "\"unknown_close_accept_count\":%" PRIu64 ","
           "\"replay_mismatch_count\":%" PRIu64 ","
           "\"open_allowed\":%" PRIu64 ","
           "\"open_cap_denied\":%" PRIu64 ","
           "\"dup_allowed\":%" PRIu64 ","
           "\"close_allowed\":%" PRIu64 ","
           "\"trace_records\":%" PRIu64 ","
           "\"mean_op_us\":%.6f,"
           "\"max_op_us\":%.6f,"
           "\"opens_within_cap\":%s,"
           "\"cap_overflow_denied\":%s,"
           "\"double_close_denied\":%s,"
           "\"foreign_close_denied\":%s,"
           "\"refcount_tracking\":%s,"
           "\"deterministic_replay\":%s,"
           "\"bounds_fail_closed\":%s,"
           "\"trace_bounded\":%s,"
           "\"finite\":%s}\n",
           g_contract_cases,
           g_contract_cases_passed,
           contract_pct,
           g_cap_overflow_accept,
           g_foreign_close_accept,
           g_double_close_accept,
           g_unknown_close_accept,
           replay_mismatch_count,
           g_open_allowed,
           g_open_cap_denied,
           g_dup_allowed,
           g_close_allowed,
           g_trace_records,
           mean_op_us,
           max_op_us,
           g_opens_within_cap ? "true" : "false",
           g_cap_overflow_denied ? "true" : "false",
           g_double_close_denied ? "true" : "false",
           g_foreign_close_denied ? "true" : "false",
           g_refcount_tracking ? "true" : "false",
           g_deterministic_replay ? "true" : "false",
           g_bounds_fail_closed ? "true" : "false",
           g_trace_bounded ? "true" : "false",
           finite ? "true" : "false");

    printf("[fd-table] contract %" PRIu64 "/%" PRIu64 " (%.2f%%), failures=%" PRIu64 "\n",
           g_contract_cases_passed, g_contract_cases, contract_pct, g_failures);
    return g_failures == 0u ? 0 : 1;
}

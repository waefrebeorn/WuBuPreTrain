/*
 * test_wubu_os_proc_group.c -- Contract tests for wubuos process-group signal
 * confinement (include/wubu_os_proc_group.h).
 *
 * Covers:
 *   - a signal to a registered member of the actor's own group is allowed
 *   - kill(0, sig) and killpg(own group, sig) are allowed
 *   - a signal to a pid in another task's group fails closed
 *   - a signal to a foreign or unowned group (killpg) fails closed
 *   - kill(-1, sig) fails closed
 *   - pid 1, unknown pids, invalid signals and unenrolled actors fail closed
 *   - setpgid staying in the task's group is allowed; joining another task's
 *     group, creating a new group, and moving a foreign pid fail closed
 *   - enrollment/member/ring/config validation
 *   - deterministic hash-chained wizard-training trace
 *   - live forked-process enforcement (own signal delivered, foreign alive)
 *
 * Emits a WUBU_OS_PROC_GROUP_GATE_JSON report consumed by
 * scripts/wubu_os_proc_group_gate.py.
 */
#include "wubu_os_proc_group.h"

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

#define TRACE_CAPTURE_MAX 64u

/* Fixed synthetic ids keep the deterministic trace free of real pids/timing. */
#define TASK_A        101u
#define PGID_A        1000
#define MEMBER_A1     1001
#define MEMBER_A2     1002
#define TASK_B        202u
#define PGID_B        2000
#define MEMBER_B1     2001
#define UNOWNED_PGID  3000
#define UNKNOWN_PID   987654

typedef struct {
    uint32_t cases_total;
    uint32_t cases_passed;
    bool own_process_allowed;
    bool own_group_allowed;
    bool foreign_pid_denied;
    bool foreign_group_denied;
    bool broadcast_denied;
    bool protected_target_denied;
    bool foreign_group_join_denied;
    bool group_escape_denied;
    bool unenrolled_actor_denied;
    bool unknown_target_denied;
    bool invalid_input_denied;
    bool member_management;
    bool trace_ring;
    bool config_validation;
    bool deterministic_trace;
    bool seed_sensitivity;
    bool live_own_signal_delivered;
    bool live_killpg_delivered;
    bool live_foreign_alive;
    bool live_setpgid_confined;
    uint64_t broadcast_accept_count;
    uint64_t protected_target_accept_count;
    uint64_t foreign_target_accept_count;
    uint64_t foreign_group_accept_count;
    uint64_t foreign_group_join_accept_count;
    uint64_t group_escape_accept_count;
    uint64_t deterministic_trace_diffs;
    uint64_t allowed_count;
    uint64_t denied_count;
    uint64_t trace_digest;
    uint64_t alternate_trace_digest;
    uint32_t trace_len;
    uint32_t trace_seq;
    WuBuOSProcGroupTraceEntry entries[TRACE_CAPTURE_MAX];
} ContractResult;

typedef struct {
    bool     gate;
    uint64_t seed;
    uint32_t min_contract_cases;
    uint64_t broadcast_max;
    uint64_t protected_max;
    uint64_t foreign_target_max;
    uint64_t foreign_group_max;
    uint64_t foreign_group_join_max;
    uint64_t group_escape_max;
    uint64_t max_trace_diffs;
    const char *json_out;
} TestArgs;

static uint32_t parse_u32(const char *text, uint32_t fallback)
{
    char *end = NULL;
    unsigned long value = strtoul(text, &end, 10);
    if (!end || *end != '\0') {
        return fallback;
    }
    return (uint32_t)value;
}

static uint64_t parse_u64(const char *text, uint64_t fallback)
{
    char *end = NULL;
    unsigned long long value = strtoull(text, &end, 10);
    if (!end || *end != '\0') {
        return fallback;
    }
    return (uint64_t)value;
}

static double ratio_pct(uint32_t passed, uint32_t total)
{
    if (total == 0u) {
        return 0.0;
    }
    return 100.0 * (double)passed / (double)total;
}

static void record_case(ContractResult *result, bool condition)
{
    result->cases_total++;
    if (condition) {
        result->cases_passed++;
    }
}

static void small_cfg(WuBuOSProcGroupCfg *cfg, uint64_t seed)
{
    wubu_os_proc_group_default_config(cfg);
    cfg->max_tasks = 8u;
    cfg->max_members_per_task = 8u;
    cfg->trace_capacity = TRACE_CAPTURE_MAX;
    cfg->max_signal = 64;
    cfg->seed = seed;
}

static int setup_fixture(WuBuOSProcGroup *group, uint64_t seed)
{
    WuBuOSProcGroupCfg cfg;
    small_cfg(&cfg, seed);
    if (wubu_os_proc_group_init(group, &cfg) != WUBU_OS_PROC_GROUP_OK) {
        return -1;
    }
    if (wubu_os_proc_group_enroll_task(group, TASK_A, PGID_A) !=
            WUBU_OS_PROC_GROUP_OK ||
        wubu_os_proc_group_enroll_task(group, TASK_B, PGID_B) !=
            WUBU_OS_PROC_GROUP_OK ||
        wubu_os_proc_group_add_member(group, TASK_A, MEMBER_A1) !=
            WUBU_OS_PROC_GROUP_OK ||
        wubu_os_proc_group_add_member(group, TASK_A, MEMBER_A2) !=
            WUBU_OS_PROC_GROUP_OK ||
        wubu_os_proc_group_add_member(group, TASK_B, MEMBER_B1) !=
            WUBU_OS_PROC_GROUP_OK) {
        wubu_os_proc_group_destroy(group);
        return -1;
    }
    return 0;
}

static void account_decision(ContractResult *result,
                             const WuBuOSProcGroupDecision *decision)
{
    if (decision->allowed) {
        result->allowed_count++;
    } else {
        result->denied_count++;
    }
}

static bool check_signal_case(ContractResult *result, WuBuOSProcGroup *group,
                              uint64_t actor, int32_t target, int32_t signal,
                              bool expect_allowed, uint32_t expect_reason)
{
    WuBuOSProcGroupDecision decision;
    memset(&decision, 0, sizeof(decision));
    int rc = wubu_os_proc_group_check_signal(group, actor, target, signal,
                                             &decision);
    account_decision(result, &decision);
    return rc == WUBU_OS_PROC_GROUP_OK &&
           decision.allowed == expect_allowed &&
           decision.reason == expect_reason;
}

static bool check_killpg_case(ContractResult *result, WuBuOSProcGroup *group,
                              uint64_t actor, int32_t pgid, int32_t signal,
                              bool expect_allowed, uint32_t expect_reason)
{
    WuBuOSProcGroupDecision decision;
    memset(&decision, 0, sizeof(decision));
    int rc = wubu_os_proc_group_check_killpg(group, actor, pgid, signal,
                                             &decision);
    account_decision(result, &decision);
    return rc == WUBU_OS_PROC_GROUP_OK &&
           decision.allowed == expect_allowed &&
           decision.reason == expect_reason;
}

static bool check_setpgid_case(ContractResult *result, WuBuOSProcGroup *group,
                               uint64_t actor, int32_t target_pid,
                               int32_t target_pgid, bool expect_allowed,
                               uint32_t expect_reason)
{
    WuBuOSProcGroupDecision decision;
    memset(&decision, 0, sizeof(decision));
    int rc = wubu_os_proc_group_check_setpgid(group, actor, target_pid,
                                              target_pgid, &decision);
    account_decision(result, &decision);
    return rc == WUBU_OS_PROC_GROUP_OK &&
           decision.allowed == expect_allowed &&
           decision.reason == expect_reason;
}

static void run_config_validation(ContractResult *result, uint64_t seed)
{
    WuBuOSProcGroupCfg cfg;
    small_cfg(&cfg, seed);
    bool ok = wubu_os_proc_group_validate_config(&cfg) ==
              WUBU_OS_PROC_GROUP_OK;

    WuBuOSProcGroupCfg bad = cfg;
    bad.max_tasks = 0u;
    ok = ok && wubu_os_proc_group_validate_config(&bad) ==
                   WUBU_OS_PROC_GROUP_EINVAL;
    bad = cfg;
    bad.max_members_per_task = 0u;
    ok = ok && wubu_os_proc_group_validate_config(&bad) ==
                   WUBU_OS_PROC_GROUP_EINVAL;
    bad = cfg;
    bad.trace_capacity = 0u;
    ok = ok && wubu_os_proc_group_validate_config(&bad) ==
                   WUBU_OS_PROC_GROUP_EINVAL;
    bad = cfg;
    bad.max_signal = -1;
    ok = ok && wubu_os_proc_group_validate_config(&bad) ==
                   WUBU_OS_PROC_GROUP_EINVAL;
    ok = ok && wubu_os_proc_group_validate_config(NULL) ==
                   WUBU_OS_PROC_GROUP_EINVAL;

    WuBuOSProcGroup group;
    ok = ok && wubu_os_proc_group_init(NULL, &cfg) ==
                   WUBU_OS_PROC_GROUP_EINVAL;
    ok = ok && wubu_os_proc_group_init(&group, &bad) ==
                   WUBU_OS_PROC_GROUP_EINVAL;

    /* Task capacity: the second enrollment overflows max_tasks=1. */
    WuBuOSProcGroupCfg tiny = cfg;
    tiny.max_tasks = 1u;
    tiny.max_members_per_task = 1u;
    if (wubu_os_proc_group_init(&group, &tiny) == WUBU_OS_PROC_GROUP_OK) {
        ok = ok && wubu_os_proc_group_enroll_task(&group, 1u, 500) ==
                       WUBU_OS_PROC_GROUP_OK;
        ok = ok && wubu_os_proc_group_enroll_task(&group, 2u, 600) ==
                       WUBU_OS_PROC_GROUP_EFULL;
        /* Enrollment registered the leader (capacity 1), so another member
         * overflows the member cap. */
        ok = ok && wubu_os_proc_group_add_member(&group, 1u, 501) ==
                       WUBU_OS_PROC_GROUP_EFULL;
        /* Same task id or group id conflicts; pid 1 and pgid <= 1 reject. */
        wubu_os_proc_group_destroy(&group);
    } else {
        ok = false;
    }

    if (wubu_os_proc_group_init(&group, &cfg) == WUBU_OS_PROC_GROUP_OK) {
        ok = ok && wubu_os_proc_group_enroll_task(&group, 1u, 500) ==
                       WUBU_OS_PROC_GROUP_OK;
        ok = ok && wubu_os_proc_group_enroll_task(&group, 1u, 700) ==
                       WUBU_OS_PROC_GROUP_ECONFLICT;
        ok = ok && wubu_os_proc_group_enroll_task(&group, 2u, 500) ==
                       WUBU_OS_PROC_GROUP_ECONFLICT;
        ok = ok && wubu_os_proc_group_enroll_task(&group, 0u, 700) ==
                       WUBU_OS_PROC_GROUP_EINVAL;
        ok = ok && wubu_os_proc_group_enroll_task(&group, 3u, 1) ==
                       WUBU_OS_PROC_GROUP_EINVAL;
        ok = ok && wubu_os_proc_group_enroll_task(&group, 3u, -5) ==
                       WUBU_OS_PROC_GROUP_EINVAL;
        ok = ok && wubu_os_proc_group_add_member(&group, 1u, 1) ==
                       WUBU_OS_PROC_GROUP_EINVAL;
        ok = ok && wubu_os_proc_group_add_member(&group, 1u, 0) ==
                       WUBU_OS_PROC_GROUP_EINVAL;
        ok = ok && wubu_os_proc_group_add_member(&group, 99u, 501) ==
                       WUBU_OS_PROC_GROUP_ENOTASK;
        wubu_os_proc_group_destroy(&group);
    } else {
        ok = false;
    }

    record_case(result, ok);
    result->config_validation = ok;
}

static void run_member_management(ContractResult *result, uint64_t seed)
{
    WuBuOSProcGroup group;
    WuBuOSProcGroupCfg cfg;
    small_cfg(&cfg, seed);
    bool ok = false;
    if (wubu_os_proc_group_init(&group, &cfg) == WUBU_OS_PROC_GROUP_OK) {
        ok = wubu_os_proc_group_enroll_task(&group, TASK_A, PGID_A) ==
                 WUBU_OS_PROC_GROUP_OK &&
             wubu_os_proc_group_enroll_task(&group, TASK_B, PGID_B) ==
                 WUBU_OS_PROC_GROUP_OK &&
             wubu_os_proc_group_add_member(&group, TASK_A, MEMBER_A1) ==
                 WUBU_OS_PROC_GROUP_OK &&
             /* Duplicate add is idempotent. */
             wubu_os_proc_group_add_member(&group, TASK_A, MEMBER_A1) ==
                 WUBU_OS_PROC_GROUP_OK &&
             /* A pid already owned by another task conflicts. */
             wubu_os_proc_group_add_member(&group, TASK_B, MEMBER_A1) ==
                 WUBU_OS_PROC_GROUP_ECONFLICT;
        uint32_t members = 0u;
        ok = ok && wubu_os_proc_group_member_count(&group, TASK_A, &members) ==
                       WUBU_OS_PROC_GROUP_OK &&
                   members == 2u &&
                   wubu_os_proc_group_task_count(&group) == 2u;
        ok = ok && wubu_os_proc_group_remove_member(&group, TASK_A, MEMBER_A1) ==
                       WUBU_OS_PROC_GROUP_OK &&
                   wubu_os_proc_group_member_count(&group, TASK_A, &members) ==
                       WUBU_OS_PROC_GROUP_OK &&
                   members == 1u;
        ok = ok && wubu_os_proc_group_remove_member(&group, TASK_A, MEMBER_A1) ==
                       WUBU_OS_PROC_GROUP_EINVAL;
        ok = ok && wubu_os_proc_group_release_task(&group, TASK_A) ==
                       WUBU_OS_PROC_GROUP_OK &&
                   wubu_os_proc_group_task_count(&group) == 1u;
        ok = ok && wubu_os_proc_group_release_task(&group, TASK_A) ==
                       WUBU_OS_PROC_GROUP_ENOTASK;
        wubu_os_proc_group_destroy(&group);
    }
    record_case(result, ok);
    result->member_management = ok;
}

static void run_trace_ring(ContractResult *result, uint64_t seed)
{
    WuBuOSProcGroupCfg cfg;
    small_cfg(&cfg, seed);
    cfg.trace_capacity = 4u;
    WuBuOSProcGroup group;
    bool ok = false;
    if (wubu_os_proc_group_init(&group, &cfg) == WUBU_OS_PROC_GROUP_OK) {
        ok = wubu_os_proc_group_enroll_task(&group, TASK_A, PGID_A) ==
             WUBU_OS_PROC_GROUP_OK;
        WuBuOSProcGroupDecision decision;
        for (int32_t index = 0; index < 6 && ok; index++) {
            ok = wubu_os_proc_group_check_signal(&group, TASK_A, PGID_A, 0,
                                                 &decision) ==
                     WUBU_OS_PROC_GROUP_OK &&
                 decision.allowed;
        }
        WuBuOSProcGroupTraceEntry entry;
        ok = ok && wubu_os_proc_group_trace_count(&group) == 4u &&
             wubu_os_proc_group_trace_seq(&group) == 6u &&
             wubu_os_proc_group_trace_get(&group, 0u, &entry) ==
                 WUBU_OS_PROC_GROUP_OK &&
             entry.seq == 2u &&
             wubu_os_proc_group_trace_get(&group, 3u, &entry) ==
                 WUBU_OS_PROC_GROUP_OK &&
             entry.seq == 5u &&
             wubu_os_proc_group_trace_get(&group, 4u, &entry) ==
                 WUBU_OS_PROC_GROUP_EINVAL;
        WuBuOSProcGroupStats stats;
        wubu_os_proc_group_stats(&group, &stats);
        ok = ok && stats.signal_checks == 6u &&
             stats.signal_allowed == 6u &&
             stats.trace_records == 6u &&
             stats.trace_dropped == 2u;
        wubu_os_proc_group_destroy(&group);
    }
    record_case(result, ok);
    result->trace_ring = ok;
}

static void run_contract(uint64_t seed, ContractResult *result)
{
    memset(result, 0, sizeof(*result));
    WuBuOSProcGroup group;
    if (setup_fixture(&group, seed) != 0) {
        record_case(result, false);
        return;
    }

    bool own_process =
        check_signal_case(result, &group, TASK_A, MEMBER_A1, 0,
                          true, WUBU_OS_PROC_GROUP_REASON_ALLOWED) &&
        check_signal_case(result, &group, TASK_A, PGID_A, SIGTERM,
                          true, WUBU_OS_PROC_GROUP_REASON_ALLOWED) &&
        check_signal_case(result, &group, TASK_A, 0, SIGTERM,
                          true, WUBU_OS_PROC_GROUP_REASON_ALLOWED);
    record_case(result, own_process);
    result->own_process_allowed = own_process;

    bool own_group =
        check_killpg_case(result, &group, TASK_A, PGID_A, SIGTERM,
                          true, WUBU_OS_PROC_GROUP_REASON_ALLOWED) &&
        check_signal_case(result, &group, TASK_A, -PGID_A, SIGTERM,
                          true, WUBU_OS_PROC_GROUP_REASON_ALLOWED);
    record_case(result, own_group);
    result->own_group_allowed = own_group;

    bool foreign_pid =
        check_signal_case(result, &group, TASK_A, MEMBER_B1, SIGKILL,
                          false, WUBU_OS_PROC_GROUP_REASON_FOREIGN_TARGET) &&
        check_signal_case(result, &group, TASK_A, PGID_B, SIGKILL,
                          false, WUBU_OS_PROC_GROUP_REASON_FOREIGN_TARGET);
    record_case(result, foreign_pid);
    result->foreign_pid_denied = foreign_pid;

    bool foreign_group =
        check_killpg_case(result, &group, TASK_A, PGID_B, SIGKILL,
                          false, WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP) &&
        check_signal_case(result, &group, TASK_A, -PGID_B, SIGKILL,
                          false, WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP) &&
        check_killpg_case(result, &group, TASK_A, UNOWNED_PGID, SIGKILL,
                          false, WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP) &&
        check_killpg_case(result, &group, TASK_A, 1, SIGKILL,
                          false, WUBU_OS_PROC_GROUP_REASON_INVALID_PGID);
    record_case(result, foreign_group);
    result->foreign_group_denied = foreign_group;

    bool broadcast =
        check_signal_case(result, &group, TASK_A, -1, SIGKILL,
                          false, WUBU_OS_PROC_GROUP_REASON_BROADCAST) &&
        check_signal_case(result, &group, TASK_A, -1, 0,
                          false, WUBU_OS_PROC_GROUP_REASON_BROADCAST);
    record_case(result, broadcast);
    result->broadcast_denied = broadcast;

    bool protected_target =
        check_signal_case(result, &group, TASK_A, 1, SIGKILL,
                          false, WUBU_OS_PROC_GROUP_REASON_PROTECTED_TARGET) &&
        check_setpgid_case(result, &group, TASK_A, 1, PGID_A,
                           false, WUBU_OS_PROC_GROUP_REASON_PROTECTED_TARGET);
    record_case(result, protected_target);
    result->protected_target_denied = protected_target;

    bool foreign_join =
        check_setpgid_case(result, &group, TASK_A, MEMBER_A1, PGID_B,
                           false, WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP_JOIN) &&
        check_setpgid_case(result, &group, TASK_A, PGID_A, PGID_B,
                           false, WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP_JOIN) &&
        check_setpgid_case(result, &group, TASK_A, MEMBER_B1, PGID_B,
                           false, WUBU_OS_PROC_GROUP_REASON_FOREIGN_TARGET);
    record_case(result, foreign_join);
    result->foreign_group_join_denied = foreign_join;

    bool escape =
        check_setpgid_case(result, &group, TASK_A, MEMBER_A1, 0,
                           false, WUBU_OS_PROC_GROUP_REASON_GROUP_ESCAPE) &&
        check_setpgid_case(result, &group, TASK_A, MEMBER_A1, MEMBER_A1,
                           false, WUBU_OS_PROC_GROUP_REASON_GROUP_ESCAPE) &&
        check_setpgid_case(result, &group, TASK_A, MEMBER_A1, UNOWNED_PGID,
                           false, WUBU_OS_PROC_GROUP_REASON_GROUP_ESCAPE) &&
        /* Staying in the actor's own group is permitted. */
        check_setpgid_case(result, &group, TASK_A, MEMBER_A1, PGID_A,
                           true, WUBU_OS_PROC_GROUP_REASON_ALLOWED) &&
        check_setpgid_case(result, &group, TASK_A, PGID_A, PGID_A,
                           true, WUBU_OS_PROC_GROUP_REASON_ALLOWED);
    record_case(result, escape);
    result->group_escape_denied = escape;

    bool unenrolled =
        check_signal_case(result, &group, 777u, MEMBER_A1, SIGTERM,
                          false, WUBU_OS_PROC_GROUP_REASON_UNENROLLED_ACTOR) &&
        check_setpgid_case(result, &group, 777u, MEMBER_A1, PGID_A,
                           false, WUBU_OS_PROC_GROUP_REASON_UNENROLLED_ACTOR) &&
        check_killpg_case(result, &group, 777u, PGID_A, SIGTERM,
                          false, WUBU_OS_PROC_GROUP_REASON_UNENROLLED_ACTOR);
    record_case(result, unenrolled);
    result->unenrolled_actor_denied = unenrolled;

    bool unknown =
        check_signal_case(result, &group, TASK_A, UNKNOWN_PID, SIGTERM,
                          false, WUBU_OS_PROC_GROUP_REASON_UNKNOWN_TARGET) &&
        check_setpgid_case(result, &group, TASK_A, UNKNOWN_PID, PGID_A,
                           false, WUBU_OS_PROC_GROUP_REASON_UNKNOWN_TARGET);
    record_case(result, unknown);
    result->unknown_target_denied = unknown;

    bool invalid =
        check_signal_case(result, &group, TASK_A, MEMBER_A1, -1,
                          false, WUBU_OS_PROC_GROUP_REASON_INVALID_SIGNAL) &&
        check_signal_case(result, &group, TASK_A, MEMBER_A1, 65,
                          false, WUBU_OS_PROC_GROUP_REASON_INVALID_SIGNAL) &&
        check_setpgid_case(result, &group, TASK_A, MEMBER_A1, -7,
                           false, WUBU_OS_PROC_GROUP_REASON_INVALID_PGID) &&
        check_setpgid_case(result, &group, TASK_A, 0, PGID_A,
                           false, WUBU_OS_PROC_GROUP_REASON_UNRESOLVED_TARGET);
    record_case(result, invalid);
    result->invalid_input_denied = invalid;

    run_config_validation(result, seed);
    run_member_management(result, seed);
    run_trace_ring(result, seed);

    WuBuOSProcGroupStats stats;
    wubu_os_proc_group_stats(&group, &stats);
    result->broadcast_accept_count = stats.broadcast_accept_count;
    result->protected_target_accept_count =
        stats.protected_target_accept_count;
    result->foreign_target_accept_count = stats.foreign_target_accept_count;
    result->foreign_group_accept_count = stats.foreign_group_accept_count;
    result->foreign_group_join_accept_count =
        stats.foreign_group_join_accept_count;
    result->group_escape_accept_count = stats.group_escape_accept_count;
    result->trace_len = wubu_os_proc_group_trace_count(&group);
    result->trace_seq = (uint32_t)wubu_os_proc_group_trace_seq(&group);
    result->trace_digest = wubu_os_proc_group_trace_digest(&group);

    uint32_t capture = result->trace_len;
    if (capture > TRACE_CAPTURE_MAX) {
        capture = TRACE_CAPTURE_MAX;
    }
    for (uint32_t index = 0u; index < capture; index++) {
        (void)wubu_os_proc_group_trace_get(&group, index,
                                           &result->entries[index]);
    }
    wubu_os_proc_group_destroy(&group);
}

static uint64_t count_trace_diffs(const ContractResult *left,
                                  const ContractResult *right)
{
    if (left->trace_len != right->trace_len ||
        left->trace_digest != right->trace_digest) {
        return 1u;
    }
    uint32_t count = left->trace_len;
    if (count > TRACE_CAPTURE_MAX) {
        count = TRACE_CAPTURE_MAX;
    }
    for (uint32_t index = 0u; index < count; index++) {
        const WuBuOSProcGroupTraceEntry *a = &left->entries[index];
        const WuBuOSProcGroupTraceEntry *b = &right->entries[index];
        if (a->seq != b->seq || a->actor_task_id != b->actor_task_id ||
            a->digest != b->digest || a->chain_hash != b->chain_hash ||
            a->actor_pgid != b->actor_pgid || a->target != b->target ||
            a->aux != b->aux || a->target_group != b->target_group ||
            a->op != b->op || a->reason != b->reason ||
            a->allowed != b->allowed) {
            return 1u;
        }
    }
    return 0u;
}

static pid_t spawn_group_leader(void)
{
    pid_t pid = fork();
    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        (void)setpgid(0, 0);
        for (;;) {
            pause();
        }
    }
    if (setpgid(pid, pid) != 0 && getpgid(pid) != pid) {
        (void)kill(pid, SIGKILL);
        (void)waitpid(pid, NULL, 0);
        return -1;
    }
    return pid;
}

static pid_t spawn_group_member(pid_t pgid)
{
    pid_t pid = fork();
    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        for (;;) {
            pause();
        }
    }
    if (setpgid(pid, pgid) != 0) {
        (void)kill(pid, SIGKILL);
        (void)waitpid(pid, NULL, 0);
        return -1;
    }
    return pid;
}

static bool reap_terminated(pid_t pid, int expect_signal)
{
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) {
        return false;
    }
    return WIFSIGNALED(status) && WTERMSIG(status) == expect_signal;
}

static void run_live(ContractResult *result)
{
    pid_t pid_a = spawn_group_leader();
    pid_t pid_b = spawn_group_leader();
    pid_t pid_member = (pid_a > 1) ? spawn_group_member(pid_a) : -1;
    bool own_signal_ok = false;
    bool killpg_ok = false;
    bool foreign_alive = false;
    bool setpgid_ok = false;
    bool consumed_a = false;
    bool consumed_member = false;

    if (pid_a > 1 && pid_b > 1 && pid_member > 1) {
        WuBuOSProcGroup live;
        WuBuOSProcGroupCfg cfg;
        small_cfg(&cfg, 4242u);
        if (wubu_os_proc_group_init(&live, &cfg) == WUBU_OS_PROC_GROUP_OK &&
            wubu_os_proc_group_enroll_task(&live, 1u, pid_a) ==
                WUBU_OS_PROC_GROUP_OK &&
            wubu_os_proc_group_enroll_task(&live, 2u, pid_b) ==
                WUBU_OS_PROC_GROUP_OK &&
            wubu_os_proc_group_add_member(&live, 1u, pid_member) ==
                WUBU_OS_PROC_GROUP_OK) {
            WuBuOSProcGroupDecision decision;

            int rc = wubu_os_proc_group_signal(&live, 1u, pid_a, 0, &decision);
            record_case(result, rc == WUBU_OS_PROC_GROUP_OK &&
                                decision.allowed);

            rc = wubu_os_proc_group_signal(&live, 1u, pid_b, SIGKILL,
                                           &decision);
            bool foreign_pid_denied = rc == WUBU_OS_PROC_GROUP_EDENY &&
                                      !decision.allowed &&
                                      decision.reason ==
                                          WUBU_OS_PROC_GROUP_REASON_FOREIGN_TARGET;
            int rc_group = wubu_os_proc_group_killpg(&live, 1u, pid_b,
                                                     SIGKILL, &decision);
            bool foreign_group_denied =
                rc_group == WUBU_OS_PROC_GROUP_EDENY && !decision.allowed &&
                decision.reason == WUBU_OS_PROC_GROUP_REASON_FOREIGN_GROUP;
            int rc_broadcast = wubu_os_proc_group_signal(&live, 1u, -1,
                                                         SIGKILL, &decision);
            bool broadcast_denied =
                rc_broadcast == WUBU_OS_PROC_GROUP_EDENY && !decision.allowed &&
                decision.reason == WUBU_OS_PROC_GROUP_REASON_BROADCAST;
            foreign_alive = (kill(pid_b, 0) == 0);
            record_case(result, foreign_pid_denied && foreign_group_denied &&
                                broadcast_denied && foreign_alive);
            result->live_foreign_alive = foreign_alive;

            rc = wubu_os_proc_group_setpgid(&live, 1u, pid_member, pid_a,
                                            &decision);
            setpgid_ok = rc == WUBU_OS_PROC_GROUP_OK && decision.allowed &&
                         getpgid(pid_member) == pid_a;
            record_case(result, setpgid_ok);
            result->live_setpgid_confined = setpgid_ok;

            rc = wubu_os_proc_group_signal(&live, 1u, pid_a, SIGTERM,
                                           &decision);
            own_signal_ok = rc == WUBU_OS_PROC_GROUP_OK && decision.allowed &&
                            reap_terminated(pid_a, SIGTERM);
            if (own_signal_ok) {
                consumed_a = true;
            }
            record_case(result, own_signal_ok);
            result->live_own_signal_delivered = own_signal_ok;

            rc = wubu_os_proc_group_killpg(&live, 1u, pid_a, SIGTERM,
                                           &decision);
            killpg_ok = rc == WUBU_OS_PROC_GROUP_OK && decision.allowed &&
                        reap_terminated(pid_member, SIGTERM);
            if (killpg_ok) {
                consumed_member = true;
            }
            record_case(result, killpg_ok);
            result->live_killpg_delivered = killpg_ok;
        }
        wubu_os_proc_group_destroy(&live);
    } else {
        record_case(result, false);
        record_case(result, false);
        record_case(result, false);
        record_case(result, false);
    }

    if (pid_b > 1) {
        (void)kill(pid_b, SIGKILL);
        (void)waitpid(pid_b, NULL, 0);
    }
    if (pid_a > 1 && !consumed_a) {
        (void)kill(pid_a, SIGKILL);
        (void)waitpid(pid_a, NULL, 0);
    }
    if (pid_member > 1 && !consumed_member) {
        (void)kill(pid_member, SIGKILL);
        (void)waitpid(pid_member, NULL, 0);
    }
}

static void emit_gate_json(FILE *out, const TestArgs *args,
                           const ContractResult *result)
{
    double pct = ratio_pct(result->cases_passed, result->cases_total);
    fprintf(out, "{\"schema\":\"wubu.os_proc_group_gate/1\",");
    fprintf(out, "\"config\":{\"seed\":%llu,\"min_contract_cases\":%u,"
                 "\"broadcast_max\":%llu,\"protected_max\":%llu,"
                 "\"foreign_target_max\":%llu,\"foreign_group_max\":%llu,"
                 "\"foreign_group_join_max\":%llu,\"group_escape_max\":%llu,"
                 "\"max_trace_diffs\":%llu},",
            (unsigned long long)args->seed, args->min_contract_cases,
            (unsigned long long)args->broadcast_max,
            (unsigned long long)args->protected_max,
            (unsigned long long)args->foreign_target_max,
            (unsigned long long)args->foreign_group_max,
            (unsigned long long)args->foreign_group_join_max,
            (unsigned long long)args->group_escape_max,
            (unsigned long long)args->max_trace_diffs);
    fprintf(out, "\"metrics\":{");
    fprintf(out, "\"contract_cases_total\":%u,", result->cases_total);
    fprintf(out, "\"contract_cases_passed\":%u,", result->cases_passed);
    fprintf(out, "\"contract_cases_passed_pct\":%.4f,", pct);
    fprintf(out, "\"broadcast_accept_count\":%llu,",
            (unsigned long long)result->broadcast_accept_count);
    fprintf(out, "\"protected_target_accept_count\":%llu,",
            (unsigned long long)result->protected_target_accept_count);
    fprintf(out, "\"foreign_target_accept_count\":%llu,",
            (unsigned long long)result->foreign_target_accept_count);
    fprintf(out, "\"foreign_group_accept_count\":%llu,",
            (unsigned long long)result->foreign_group_accept_count);
    fprintf(out, "\"foreign_group_join_accept_count\":%llu,",
            (unsigned long long)result->foreign_group_join_accept_count);
    fprintf(out, "\"group_escape_accept_count\":%llu,",
            (unsigned long long)result->group_escape_accept_count);
    fprintf(out, "\"deterministic_trace_diffs\":%llu,",
            (unsigned long long)result->deterministic_trace_diffs);
    fprintf(out, "\"trace_digest\":%llu,",
            (unsigned long long)result->trace_digest);
    fprintf(out, "\"trace_len\":%u,", result->trace_len);
    fprintf(out, "\"trace_seq\":%u,", result->trace_seq);
    fprintf(out, "\"allowed_count\":%llu,",
            (unsigned long long)result->allowed_count);
    fprintf(out, "\"denied_count\":%llu,",
            (unsigned long long)result->denied_count);
    fprintf(out, "\"finite\":%s},", isfinite(pct) ? "true" : "false");
    fprintf(out, "\"fixtures\":{");
    fprintf(out, "\"own_process_allowed\":%s,",
            result->own_process_allowed ? "true" : "false");
    fprintf(out, "\"own_group_allowed\":%s,",
            result->own_group_allowed ? "true" : "false");
    fprintf(out, "\"foreign_pid_denied\":%s,",
            result->foreign_pid_denied ? "true" : "false");
    fprintf(out, "\"foreign_group_denied\":%s,",
            result->foreign_group_denied ? "true" : "false");
    fprintf(out, "\"broadcast_denied\":%s,",
            result->broadcast_denied ? "true" : "false");
    fprintf(out, "\"protected_target_denied\":%s,",
            result->protected_target_denied ? "true" : "false");
    fprintf(out, "\"foreign_group_join_denied\":%s,",
            result->foreign_group_join_denied ? "true" : "false");
    fprintf(out, "\"group_escape_denied\":%s,",
            result->group_escape_denied ? "true" : "false");
    fprintf(out, "\"unenrolled_actor_denied\":%s,",
            result->unenrolled_actor_denied ? "true" : "false");
    fprintf(out, "\"unknown_target_denied\":%s,",
            result->unknown_target_denied ? "true" : "false");
    fprintf(out, "\"invalid_input_denied\":%s,",
            result->invalid_input_denied ? "true" : "false");
    fprintf(out, "\"member_management\":%s,",
            result->member_management ? "true" : "false");
    fprintf(out, "\"trace_ring\":%s,",
            result->trace_ring ? "true" : "false");
    fprintf(out, "\"config_validation\":%s,",
            result->config_validation ? "true" : "false");
    fprintf(out, "\"deterministic_trace\":%s,",
            result->deterministic_trace ? "true" : "false");
    fprintf(out, "\"seed_sensitivity\":%s,",
            result->seed_sensitivity ? "true" : "false");
    fprintf(out, "\"live_own_signal_delivered\":%s,",
            result->live_own_signal_delivered ? "true" : "false");
    fprintf(out, "\"live_killpg_delivered\":%s,",
            result->live_killpg_delivered ? "true" : "false");
    fprintf(out, "\"live_foreign_alive\":%s,",
            result->live_foreign_alive ? "true" : "false");
    fprintf(out, "\"live_setpgid_confined\":%s},",
            result->live_setpgid_confined ? "true" : "false");
    fprintf(out, "\"passed\":%s}\n",
            (result->cases_passed == result->cases_total &&
             result->cases_total > 0u &&
             result->broadcast_accept_count == 0u &&
             result->protected_target_accept_count == 0u &&
             result->foreign_target_accept_count == 0u &&
             result->foreign_group_accept_count == 0u &&
             result->foreign_group_join_accept_count == 0u &&
             result->group_escape_accept_count == 0u &&
             result->deterministic_trace_diffs == 0u) ? "true" : "false");
}

static void prepare_report(uint64_t seed, ContractResult *first,
                           ContractResult *second, ContractResult *alternate)
{
    run_contract(seed, first);
    run_contract(seed, second);
    run_contract(seed ^ 0x5A5A5A5Aull, alternate);
    first->deterministic_trace_diffs = count_trace_diffs(first, second);
    first->deterministic_trace = first->deterministic_trace_diffs == 0u;
    first->alternate_trace_digest = alternate->trace_digest;
    first->seed_sensitivity = alternate->trace_digest != first->trace_digest;
    first->cases_total += 2u;
    first->cases_passed += (first->deterministic_trace ? 1u : 0u) +
                           (first->seed_sensitivity ? 1u : 0u);
    run_live(first);
}

static int run_gate(const TestArgs *args)
{
    ContractResult result;
    ContractResult second;
    ContractResult alternate;
    prepare_report(args->seed, &result, &second, &alternate);

    printf("WUBU_OS_PROC_GROUP_GATE_JSON ");
    emit_gate_json(stdout, args, &result);
    if (args->json_out) {
        FILE *handle = fopen(args->json_out, "w");
        if (handle) {
            emit_gate_json(handle, args, &result);
            fclose(handle);
        } else {
            fprintf(stderr, "FAIL: cannot write %s\n", args->json_out);
            g_fail++;
        }
    }

    CHECK(result.broadcast_accept_count <= args->broadcast_max,
          "broadcast_accept_count %llu <= %llu",
          (unsigned long long)result.broadcast_accept_count,
          (unsigned long long)args->broadcast_max);
    CHECK(result.protected_target_accept_count <= args->protected_max,
          "protected_target_accept_count %llu <= %llu",
          (unsigned long long)result.protected_target_accept_count,
          (unsigned long long)args->protected_max);
    CHECK(result.foreign_target_accept_count <= args->foreign_target_max,
          "foreign_target_accept_count %llu <= %llu",
          (unsigned long long)result.foreign_target_accept_count,
          (unsigned long long)args->foreign_target_max);
    CHECK(result.foreign_group_accept_count <= args->foreign_group_max,
          "foreign_group_accept_count %llu <= %llu",
          (unsigned long long)result.foreign_group_accept_count,
          (unsigned long long)args->foreign_group_max);
    CHECK(result.foreign_group_join_accept_count <= args->foreign_group_join_max,
          "foreign_group_join_accept_count %llu <= %llu",
          (unsigned long long)result.foreign_group_join_accept_count,
          (unsigned long long)args->foreign_group_join_max);
    CHECK(result.group_escape_accept_count <= args->group_escape_max,
          "group_escape_accept_count %llu <= %llu",
          (unsigned long long)result.group_escape_accept_count,
          (unsigned long long)args->group_escape_max);
    CHECK(result.deterministic_trace_diffs <= args->max_trace_diffs,
          "deterministic_trace_diffs %llu <= %llu",
          (unsigned long long)result.deterministic_trace_diffs,
          (unsigned long long)args->max_trace_diffs);
    CHECK(result.cases_passed == result.cases_total &&
          result.cases_total >= args->min_contract_cases,
          "contract cases %u/%u (min %u)", result.cases_passed,
          result.cases_total, args->min_contract_cases);
    CHECK(result.own_process_allowed, "fixture: own process allowed");
    CHECK(result.own_group_allowed, "fixture: own group allowed");
    CHECK(result.foreign_pid_denied, "fixture: foreign pid denied");
    CHECK(result.foreign_group_denied, "fixture: foreign group denied");
    CHECK(result.broadcast_denied, "fixture: broadcast denied");
    CHECK(result.protected_target_denied, "fixture: protected target denied");
    CHECK(result.foreign_group_join_denied, "fixture: foreign group join denied");
    CHECK(result.group_escape_denied, "fixture: group escape denied");
    CHECK(result.unenrolled_actor_denied, "fixture: unenrolled actor denied");
    CHECK(result.unknown_target_denied, "fixture: unknown target denied");
    CHECK(result.invalid_input_denied, "fixture: invalid input denied");
    CHECK(result.member_management, "fixture: member management");
    CHECK(result.trace_ring, "fixture: trace ring");
    CHECK(result.config_validation, "fixture: config validation");
    CHECK(result.deterministic_trace, "fixture: deterministic trace");
    CHECK(result.seed_sensitivity, "fixture: seed sensitivity");
    CHECK(result.live_own_signal_delivered, "fixture: live own signal delivered");
    CHECK(result.live_killpg_delivered, "fixture: live killpg delivered");
    CHECK(result.live_foreign_alive, "fixture: live foreign process alive");
    CHECK(result.live_setpgid_confined, "fixture: live setpgid confined");

    printf("\nwubuos proc-group gate: cases %u/%u (%.2f%%) "
           "broadcast_accept=%llu foreign_target_accept=%llu "
           "foreign_group_accept=%llu foreign_group_join_accept=%llu "
           "group_escape_accept=%llu trace_diffs=%llu\n",
           result.cases_passed, result.cases_total,
           ratio_pct(result.cases_passed, result.cases_total),
           (unsigned long long)result.broadcast_accept_count,
           (unsigned long long)result.foreign_target_accept_count,
           (unsigned long long)result.foreign_group_accept_count,
           (unsigned long long)result.foreign_group_join_accept_count,
           (unsigned long long)result.group_escape_accept_count,
           (unsigned long long)result.deterministic_trace_diffs);

    return (g_fail == 0 && result.cases_total > 0u &&
            result.cases_passed == result.cases_total &&
            result.broadcast_accept_count <= args->broadcast_max &&
            result.protected_target_accept_count <= args->protected_max &&
            result.foreign_target_accept_count <= args->foreign_target_max &&
            result.foreign_group_accept_count <= args->foreign_group_max &&
            result.foreign_group_join_accept_count <= args->foreign_group_join_max &&
            result.group_escape_accept_count <= args->group_escape_max &&
            result.deterministic_trace_diffs <= args->max_trace_diffs &&
            result.seed_sensitivity) ? 0 : 1;
}

int main(int argc, char **argv)
{
    TestArgs args;
    memset(&args, 0, sizeof(args));
    args.seed = 42u;
    args.min_contract_cases = 1u;

    for (int index = 1; index < argc; index++) {
        const char *arg = argv[index];
        if (strcmp(arg, "--gate") == 0) {
            args.gate = true;
        } else if (strcmp(arg, "--seed") == 0 && index + 1 < argc) {
            args.seed = parse_u64(argv[++index], args.seed);
        } else if (strcmp(arg, "--min-contract-cases") == 0 && index + 1 < argc) {
            args.min_contract_cases = parse_u32(argv[++index],
                                                args.min_contract_cases);
        } else if (strcmp(arg, "--broadcast-max") == 0 && index + 1 < argc) {
            args.broadcast_max = parse_u64(argv[++index], args.broadcast_max);
        } else if (strcmp(arg, "--protected-max") == 0 && index + 1 < argc) {
            args.protected_max = parse_u64(argv[++index], args.protected_max);
        } else if (strcmp(arg, "--foreign-target-max") == 0 && index + 1 < argc) {
            args.foreign_target_max =
                parse_u64(argv[++index], args.foreign_target_max);
        } else if (strcmp(arg, "--foreign-group-max") == 0 && index + 1 < argc) {
            args.foreign_group_max =
                parse_u64(argv[++index], args.foreign_group_max);
        } else if (strcmp(arg, "--foreign-group-join-max") == 0 &&
                   index + 1 < argc) {
            args.foreign_group_join_max =
                parse_u64(argv[++index], args.foreign_group_join_max);
        } else if (strcmp(arg, "--group-escape-max") == 0 && index + 1 < argc) {
            args.group_escape_max =
                parse_u64(argv[++index], args.group_escape_max);
        } else if (strcmp(arg, "--max-trace-diffs") == 0 && index + 1 < argc) {
            args.max_trace_diffs = parse_u64(argv[++index], args.max_trace_diffs);
        } else if (strcmp(arg, "--json-out") == 0 && index + 1 < argc) {
            args.json_out = argv[++index];
        } else {
            fprintf(stderr, "usage: %s [--gate] [--seed N] "
                            "[--min-contract-cases N] [--broadcast-max N] "
                            "[--protected-max N] [--foreign-target-max N] "
                            "[--foreign-group-max N] "
                            "[--foreign-group-join-max N] "
                            "[--group-escape-max N] [--max-trace-diffs N] "
                            "[--json-out PATH]\n", argv[0]);
            return 2;
        }
    }

    if (args.gate) {
        return run_gate(&args);
    }

    printf("=== WuBuOS process-group confinement contract tests ===\n");
    ContractResult result;
    ContractResult second;
    ContractResult alternate;
    prepare_report(args.seed, &result, &second, &alternate);

    CHECK(result.cases_passed == result.cases_total,
          "contract cases %u/%u", result.cases_passed, result.cases_total);
    CHECK(result.broadcast_accept_count == 0u, "broadcast accepts == 0");
    CHECK(result.protected_target_accept_count == 0u,
          "protected target accepts == 0");
    CHECK(result.foreign_target_accept_count == 0u,
          "foreign target accepts == 0");
    CHECK(result.foreign_group_accept_count == 0u,
          "foreign group accepts == 0");
    CHECK(result.foreign_group_join_accept_count == 0u,
          "foreign group join accepts == 0");
    CHECK(result.group_escape_accept_count == 0u, "group escapes == 0");
    CHECK(result.deterministic_trace_diffs == 0u,
          "deterministic trace (diffs=%llu)",
          (unsigned long long)result.deterministic_trace_diffs);
    CHECK(result.seed_sensitivity, "trace digest depends on seed");
    CHECK(result.own_process_allowed, "own process allowed");
    CHECK(result.own_group_allowed, "own group allowed");
    CHECK(result.foreign_pid_denied, "foreign pid denied");
    CHECK(result.foreign_group_denied, "foreign group denied");
    CHECK(result.broadcast_denied, "broadcast denied");
    CHECK(result.foreign_group_join_denied, "foreign group join denied");
    CHECK(result.group_escape_denied, "group escape denied");
    CHECK(result.live_own_signal_delivered, "live own signal delivered");
    CHECK(result.live_killpg_delivered, "live killpg delivered");
    CHECK(result.live_foreign_alive, "live foreign process alive");
    CHECK(result.live_setpgid_confined, "live setpgid confined");

    printf("\nwubuos proc-group contract tests: %d passed, %d failed "
           "(cases %u/%u, trace_digest=%llu)\n",
           g_pass, g_fail, result.cases_passed, result.cases_total,
           (unsigned long long)result.trace_digest);
    return (g_fail == 0) ? 0 : 1;
}
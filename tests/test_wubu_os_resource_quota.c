/*
 * test_wubu_os_resource_quota.c -- Contract suite for the WuBuOS non-token
 * resource accounting quota engine.
 *
 * Covers:
 *   - per-task budgets for child processes, wall-clock time, bytes written
 *     and output bytes
 *   - admission refusal before consumption, with zero partial debits across
 *     single-kind and multi-resource atomic requests
 *   - sticky exhaustion that refuses smaller requests until an explicit reset
 *   - exact-to-budget closure, unlimited-budget sentinel, overflow safety
 *   - task isolation, duplicate/unknown task handling, close/reopen
 *   - deterministic chained decision trace, ring bound and optional NDJSON
 *     journal
 *
 * Emits a WUBU_OS_RESOURCE_QUOTA_GATE_JSON report consumed by
 * scripts/wubu_os_resource_quota_gate.py.
 */
#include "wubu_os_resource_quota.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    uint32_t contract_total;
    uint32_t contract_passed;
    uint32_t failures;
    uint32_t over_budget_accepts;
    uint32_t partial_debit_refusals;
    uint32_t sticky_violations;
    uint32_t reset_recoveries;
    uint32_t determinism_diffs;
    uint32_t kind_probes[WUBU_OS_RESOURCE_KIND_COUNT];
    uint32_t chain_records_total;
    uint32_t chain_records_with_digest;
    uint32_t chain_link_mismatches;
    uint32_t journal_failure_surfaced;
    uint64_t journal_records;
    uint64_t journal_file_records;
} TestCounters;

static TestCounters g;

static void check(bool cond, const char *name)
{
    g.contract_total++;
    if (cond) {
        g.contract_passed++;
    } else {
        g.failures++;
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static uint32_t parse_u32(const char *s, uint32_t fallback)
{
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint32_t)v;
}

static uint64_t parse_u64(const char *s, uint64_t fallback)
{
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint64_t)v;
}

typedef struct {
    bool     gate;
    uint64_t seed;
    uint32_t trace_capacity;
} TestArgs;

static void parse_args(int argc, char **argv, TestArgs *args)
{
    memset(args, 0, sizeof(*args));
    args->seed = 42u;
    args->trace_capacity = 64u;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            args->gate = true;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            args->seed = parse_u64(argv[++i], args->seed);
        } else if (strcmp(argv[i], "--trace-capacity") == 0 && i + 1 < argc) {
            args->trace_capacity = parse_u32(argv[++i], args->trace_capacity);
        }
    }
}

static WuBuOSResourceBudgets make_budgets(uint64_t child, uint64_t wall,
                                          uint64_t bytes, uint64_t output)
{
    WuBuOSResourceBudgets b;
    b.child_processes = child;
    b.wall_clock_ms = wall;
    b.bytes_written = bytes;
    b.output_bytes = output;
    return b;
}

static WuBuOSResourceRequest make_request(uint64_t child, uint64_t wall,
                                          uint64_t bytes, uint64_t output)
{
    WuBuOSResourceRequest r;
    r.child_processes = child;
    r.wall_clock_ms = wall;
    r.bytes_written = bytes;
    r.output_bytes = output;
    return r;
}

static WuBuOSResourceUsage get_usage(WuBuOSResourceQuotaEngine *engine,
                                     uint64_t task_id)
{
    WuBuOSResourceUsage u;
    memset(&u, 0, sizeof(u));
    (void)wubu_os_resource_quota_task_get(engine, task_id, NULL, &u, NULL);
    return u;
}

static uint8_t get_exhausted(WuBuOSResourceQuotaEngine *engine, uint64_t task_id)
{
    uint8_t mask = 0u;
    (void)wubu_os_resource_quota_task_get(engine, task_id, NULL, NULL, &mask);
    return mask;
}

static bool usage_equal(const WuBuOSResourceUsage *a, const WuBuOSResourceUsage *b)
{
    return a->child_processes == b->child_processes &&
           a->wall_clock_ms == b->wall_clock_ms &&
           a->bytes_written == b->bytes_written &&
           a->output_bytes == b->output_bytes;
}

/* Expect an over-budget refusal and require zero partial debit. */
static WuBuOSResourceQuotaDecision expect_over_budget(WuBuOSResourceQuotaEngine *engine,
                                                      uint64_t task_id,
                                                      const WuBuOSResourceRequest *req,
                                                      const char *name)
{
    WuBuOSResourceUsage before = get_usage(engine, task_id);
    WuBuOSResourceQuotaDecision d;
    memset(&d, 0, sizeof(d));
    int rc = wubu_os_resource_quota_request(engine, task_id, req, &d);
    WuBuOSResourceUsage after = get_usage(engine, task_id);
    if (rc == WUBU_OS_RESOURCE_QUOTA_OK ||
        d.verdict == WUBU_OS_RESOURCE_QUOTA_VERDICT_ALLOW) {
        g.over_budget_accepts++;
        fprintf(stderr, "FAIL over-budget request accepted [%s]\n", name);
    }
    if (!usage_equal(&before, &after)) {
        g.partial_debit_refusals++;
        fprintf(stderr, "FAIL partial debit on refusal [%s]\n", name);
    }
    return d;
}

static WuBuOSResourceQuotaDecision expect_sticky(WuBuOSResourceQuotaEngine *engine,
                                                 uint64_t task_id,
                                                 const WuBuOSResourceRequest *req,
                                                 const char *name)
{
    WuBuOSResourceUsage before = get_usage(engine, task_id);
    WuBuOSResourceQuotaDecision d;
    memset(&d, 0, sizeof(d));
    int rc = wubu_os_resource_quota_request(engine, task_id, req, &d);
    WuBuOSResourceUsage after = get_usage(engine, task_id);
    if (rc == WUBU_OS_RESOURCE_QUOTA_OK ||
        d.verdict == WUBU_OS_RESOURCE_QUOTA_VERDICT_ALLOW) {
        g.sticky_violations++;
        g.over_budget_accepts++;
        fprintf(stderr, "FAIL sticky exhaustion accepted [%s]\n", name);
    }
    if (!usage_equal(&before, &after)) {
        g.partial_debit_refusals++;
        fprintf(stderr, "FAIL partial debit on sticky refusal [%s]\n", name);
    }
    return d;
}

static void exercise_cfg(void)
{
    WuBuOSResourceQuotaCfg cfg;
    wubu_os_resource_quota_default_cfg(&cfg);
    check(wubu_os_resource_quota_validate_cfg(&cfg) == WUBU_OS_RESOURCE_QUOTA_OK,
          "default cfg valid");

    WuBuOSResourceQuotaCfg bad = cfg;
    bad.max_tasks = 0u;
    check(wubu_os_resource_quota_validate_cfg(&bad) == WUBU_OS_RESOURCE_QUOTA_EBOUND,
          "zero max_tasks rejected");
    bad = cfg;
    bad.trace_capacity = 0u;
    check(wubu_os_resource_quota_validate_cfg(&bad) == WUBU_OS_RESOURCE_QUOTA_EBOUND,
          "zero trace_capacity rejected");
    bad = cfg;
    bad.journal_enabled = true;
    bad.journal_path[0] = '\0';
    check(wubu_os_resource_quota_validate_cfg(&bad) == WUBU_OS_RESOURCE_QUOTA_EINVAL,
          "journal without path rejected");

    WuBuOSResourceQuotaEngine engine;
    check(wubu_os_resource_quota_init(&engine, &bad) == WUBU_OS_RESOURCE_QUOTA_EINVAL,
          "init rejects invalid cfg");
    check(!engine.ready, "invalid init leaves engine unready");
}

static void exercise_budgets_and_refusals(void)
{
    WuBuOSResourceQuotaCfg cfg;
    wubu_os_resource_quota_default_cfg(&cfg);
    WuBuOSResourceQuotaEngine engine;
    check(wubu_os_resource_quota_init(&engine, &cfg) == WUBU_OS_RESOURCE_QUOTA_OK,
          "engine init");
    check(engine.ready, "engine ready after init");

    WuBuOSResourceBudgets budgets = make_budgets(2u, 1000u, 4096u, 512u);
    check(wubu_os_resource_quota_task_open(&engine, 100u, &budgets) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "task open");
    check(wubu_os_resource_quota_task_open(&engine, 100u, &budgets) ==
          WUBU_OS_RESOURCE_QUOTA_EDUP, "duplicate task rejected");

    WuBuOSResourceUsage u = get_usage(&engine, 100u);
    check(u.child_processes == 0u && u.wall_clock_ms == 0u &&
          u.bytes_written == 0u && u.output_bytes == 0u,
          "fresh task usage is zero");

    /* Allowed single-kind debit. */
    WuBuOSResourceQuotaDecision d;
    check(wubu_os_resource_quota_charge(&engine, 100u,
                                        WUBU_OS_RESOURCE_CHILD_PROCESSES, 1u,
                                        &d) == WUBU_OS_RESOURCE_QUOTA_OK,
          "allow child charge");
    check(d.verdict == WUBU_OS_RESOURCE_QUOTA_VERDICT_ALLOW &&
          d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_OK &&
          d.usage_after[WUBU_OS_RESOURCE_CHILD_PROCESSES] == 1u,
          "child charge debited exactly");
    check(d.chain_digest != 0u, "allow decision carries chain digest");
    check(get_usage(&engine, 100u).child_processes == 1u,
          "child usage updated");

    /* Non-mutating check refuses without debiting or tracing. */
    uint32_t trace_before = wubu_os_resource_quota_trace_count(&engine);
    WuBuOSResourceRequest too_many = make_request(2u, 0u, 0u, 0u);
    check(wubu_os_resource_quota_check(&engine, 100u, &too_many, &d) ==
          WUBU_OS_RESOURCE_QUOTA_EREFUSED, "check reports over budget");
    check(d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET &&
          d.usage_after[WUBU_OS_RESOURCE_CHILD_PROCESSES] == 1u,
          "check decision does not debit");
    check(get_usage(&engine, 100u).child_processes == 1u &&
          wubu_os_resource_quota_trace_count(&engine) == trace_before,
          "check is non-mutating");

    /* Exact-to-budget charge closes the kind and marks it exhausted. */
    check(wubu_os_resource_quota_charge(&engine, 100u,
                                        WUBU_OS_RESOURCE_CHILD_PROCESSES, 1u,
                                        &d) == WUBU_OS_RESOURCE_QUOTA_OK,
          "exact child charge allowed");
    check(get_usage(&engine, 100u).child_processes == 2u,
          "exact child usage equals budget");
    check((get_exhausted(&engine, 100u) &
           (1u << WUBU_OS_RESOURCE_CHILD_PROCESSES)) != 0u,
          "exact budget latches exhaustion");

    WuBuOSResourceRequest child_one = make_request(1u, 0u, 0u, 0u);
    d = expect_sticky(&engine, 100u, &child_one, "child sticky");
    check(d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_EXHAUSTED,
          "sticky child reports exhausted");

    /* Explicit reset clears usage and exhaustion; charge works again. */
    check(wubu_os_resource_quota_task_reset(&engine, 100u) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "task reset");
    check(get_usage(&engine, 100u).child_processes == 0u &&
          get_exhausted(&engine, 100u) == 0u, "reset clears usage and exhaustion");
    check(wubu_os_resource_quota_charge(&engine, 100u,
                                        WUBU_OS_RESOURCE_CHILD_PROCESSES, 2u,
                                        &d) == WUBU_OS_RESOURCE_QUOTA_OK,
          "charge after reset allowed");
    g.reset_recoveries++;

    /* Per-kind over-budget refusal for the remaining three resources. */
    WuBuOSResourceRequest over_wall = make_request(0u, 1001u, 0u, 0u);
    d = expect_over_budget(&engine, 100u, &over_wall, "wall over budget");
    g.kind_probes[WUBU_OS_RESOURCE_WALL_CLOCK_MS]++;
    check(d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET &&
          (d.over_mask & (1u << WUBU_OS_RESOURCE_WALL_CLOCK_MS)) != 0u,
          "wall refusal classified");

    /* Exact wall-clock budget on a fresh task closes the kind. */
    check(wubu_os_resource_quota_task_open(&engine, 105u, &budgets) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "wall task open");
    WuBuOSResourceRequest wall_ok = make_request(0u, 1000u, 0u, 0u);
    check(wubu_os_resource_quota_request(&engine, 105u, &wall_ok, &d) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "wall exact budget allowed");
    check((get_exhausted(&engine, 105u) &
           (1u << WUBU_OS_RESOURCE_WALL_CLOCK_MS)) != 0u,
          "wall exact budget latches exhaustion");

    WuBuOSResourceRequest over_bytes = make_request(0u, 0u, 4097u, 0u);
    d = expect_over_budget(&engine, 100u, &over_bytes, "bytes over budget");
    g.kind_probes[WUBU_OS_RESOURCE_BYTES_WRITTEN]++;
    check(d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET &&
          (d.over_mask & (1u << WUBU_OS_RESOURCE_BYTES_WRITTEN)) != 0u,
          "bytes refusal classified");

    WuBuOSResourceRequest over_output = make_request(0u, 0u, 0u, 513u);
    d = expect_over_budget(&engine, 100u, &over_output, "output over budget");
    g.kind_probes[WUBU_OS_RESOURCE_OUTPUT_BYTES]++;
    check(d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET &&
          (d.over_mask & (1u << WUBU_OS_RESOURCE_OUTPUT_BYTES)) != 0u,
          "output refusal classified");

    /* Child over-budget probe on a fresh task. */
    check(wubu_os_resource_quota_task_open(&engine, 101u, &budgets) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "second task open");
    WuBuOSResourceRequest over_child = make_request(3u, 0u, 0u, 0u);
    d = expect_over_budget(&engine, 101u, &over_child, "child over budget");
    g.kind_probes[WUBU_OS_RESOURCE_CHILD_PROCESSES]++;
    check(d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET &&
          (d.over_mask & (1u << WUBU_OS_RESOURCE_CHILD_PROCESSES)) != 0u,
          "child refusal classified");

    /* Multi-resource atomic refusal on a fresh task: child/bytes fit,
     * output exceeds, so nothing is debited. */
    check(wubu_os_resource_quota_task_open(&engine, 104u, &budgets) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "atomic task open");
    WuBuOSResourceRequest mixed = make_request(1u, 50u, 50u, 600u);
    d = expect_over_budget(&engine, 104u, &mixed, "mixed atomic refusal");
    check(get_usage(&engine, 104u).child_processes == 0u &&
          get_usage(&engine, 104u).bytes_written == 0u,
          "multi-resource refusal debits nothing");
    check(d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET &&
          d.usage_after[WUBU_OS_RESOURCE_CHILD_PROCESSES] == 0u &&
          d.usage_before[WUBU_OS_RESOURCE_CHILD_PROCESSES] == 0u,
          "decision records unchanged usage on refusal");

    /* Explicit reset clears sticky exhaustion and admits the fitting request. */
    check(wubu_os_resource_quota_task_reset(&engine, 104u) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "atomic task reset");
    WuBuOSResourceRequest mixed_ok = make_request(1u, 50u, 50u, 100u);
    check(wubu_os_resource_quota_request(&engine, 104u, &mixed_ok, &d) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "multi-resource allow within budget");
    check(get_usage(&engine, 104u).child_processes == 1u &&
          get_usage(&engine, 104u).wall_clock_ms == 50u &&
          get_usage(&engine, 104u).bytes_written == 50u &&
          get_usage(&engine, 104u).output_bytes == 100u,
          "multi-resource allow debits all kinds");
    g.reset_recoveries++;

    /* Task isolation: task 100 is exhausted for child but 104 is unaffected. */
    check((get_exhausted(&engine, 100u) &
           (1u << WUBU_OS_RESOURCE_CHILD_PROCESSES)) != 0u &&
          (get_exhausted(&engine, 104u) &
           (1u << WUBU_OS_RESOURCE_CHILD_PROCESSES)) == 0u,
          "task isolation keeps exhaustion per-task");

    WuBuOSResourceRequest zero1 = make_request(0u, 0u, 0u, 0u);
    check(wubu_os_resource_quota_request(&engine, 104u, &zero1, &d) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "zero request allowed no-op");

    /* Unknown task and invalid kind. */
    check(wubu_os_resource_quota_request(&engine, 999u, &zero1, &d) ==
          WUBU_OS_RESOURCE_QUOTA_ETASK, "unknown task request refused");
    check(d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_UNKNOWN_TASK,
          "unknown task reason");
    check(wubu_os_resource_quota_task_reset(&engine, 999u) ==
          WUBU_OS_RESOURCE_QUOTA_ETASK, "reset unknown task refused");
    check(wubu_os_resource_quota_task_close(&engine, 999u) ==
          WUBU_OS_RESOURCE_QUOTA_ETASK, "close unknown task refused");
    check(wubu_os_resource_quota_charge(&engine, 101u,
                                        (WuBuOSResourceKind)99, 1u, &d) ==
          WUBU_OS_RESOURCE_QUOTA_EINVAL, "invalid kind refused");

    /* Close and reopen task clears state. */
    check(wubu_os_resource_quota_task_close(&engine, 100u) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "task close");
    check(wubu_os_resource_quota_task_get(&engine, 100u, NULL, NULL, NULL) ==
          WUBU_OS_RESOURCE_QUOTA_ETASK, "closed task missing");
    check(wubu_os_resource_quota_task_open(&engine, 100u, &budgets) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "reopen task");
    check(get_usage(&engine, 100u).child_processes == 0u,
          "reopened task usage reset");

    /* Unlimited budget sentinel and overflow guard. */
    WuBuOSResourceBudgets unlimited = make_budgets(
        WUBU_OS_RESOURCE_QUOTA_UNLIMITED, WUBU_OS_RESOURCE_QUOTA_UNLIMITED,
        WUBU_OS_RESOURCE_QUOTA_UNLIMITED, WUBU_OS_RESOURCE_QUOTA_UNLIMITED);
    check(wubu_os_resource_quota_task_open(&engine, 102u, &unlimited) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "unlimited task open");
    WuBuOSResourceRequest huge = make_request(0u, 0u, UINT64_MAX, 0u);
    check(wubu_os_resource_quota_request(&engine, 102u, &huge, &d) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "unlimited accepts UINT64_MAX");
    check(get_usage(&engine, 102u).bytes_written == UINT64_MAX,
          "unlimited usage recorded without wrap");
    WuBuOSResourceRequest tiny = make_request(0u, 0u, 1u, 0u);
    d = expect_over_budget(&engine, 102u, &tiny, "overflow guard after max");
    check(d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET,
          "overflow guard classified");

    WuBuOSResourceBudgets tiny_budget = make_budgets(0u, 0u, 10u, 0u);
    check(wubu_os_resource_quota_task_open(&engine, 103u, &tiny_budget) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "overflow task open");
    WuBuOSResourceRequest overflow_req = make_request(0u, 0u, UINT64_MAX, 0u);
    d = expect_over_budget(&engine, 103u, &overflow_req, "overflow request");
    check(get_usage(&engine, 103u).bytes_written == 0u &&
          d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET,
          "overflow request refused without wrap");

    WuBuOSResourceQuotaStats stats;
    wubu_os_resource_quota_stats(&engine, &stats);
    check(stats.requests >= 15u && stats.allowed >= 5u && stats.refused >= 5u,
          "request counters advance");
    check(stats.over_budget_refusals >= 4u && stats.exhausted_refusals >= 1u,
          "refusal counters classified");
    check(stats.tasks_opened >= 4u && stats.tasks_reset >= 1u &&
          stats.tasks_closed >= 1u, "lifecycle counters advance");

    wubu_os_resource_quota_destroy(&engine);
}

static uint64_t run_scenario(uint64_t seed)
{
    WuBuOSResourceQuotaCfg cfg;
    wubu_os_resource_quota_default_cfg(&cfg);
    cfg.trace_capacity = 32u;
    WuBuOSResourceQuotaEngine engine;
    (void)wubu_os_resource_quota_init(&engine, &cfg);

    WuBuOSResourceBudgets budgets = make_budgets(2u, 100u, 1000u, 256u);
    (void)wubu_os_resource_quota_task_open(&engine, seed, &budgets);
    WuBuOSResourceQuotaDecision d;
    WuBuOSResourceRequest r1 = make_request(1u, 40u, 100u, 64u);
    (void)wubu_os_resource_quota_request(&engine, seed, &r1, &d);
    WuBuOSResourceRequest r2 = make_request(1u, 80u, 100u, 64u);
    (void)wubu_os_resource_quota_request(&engine, seed, &r2, &d);
    (void)wubu_os_resource_quota_task_reset(&engine, seed);
    WuBuOSResourceRequest r3 = make_request(0u, 100u, 1000u, 256u);
    (void)wubu_os_resource_quota_request(&engine, seed, &r3, &d);
    uint64_t digest = wubu_os_resource_quota_trace_digest(&engine);
    wubu_os_resource_quota_destroy(&engine);
    return digest;
}

static void exercise_determinism_and_trace(const TestArgs *args)
{
    uint64_t digest_a = run_scenario(args->seed);
    uint64_t digest_b = run_scenario(args->seed);
    if (digest_a == 0u || digest_a != digest_b) g.determinism_diffs++;
    check(digest_a != 0u, "trace digest nonzero");
    check(digest_a == digest_b, "trace digest deterministic");

    /* Trace ring bound: only the newest records are retained. */
    WuBuOSResourceQuotaCfg cfg;
    wubu_os_resource_quota_default_cfg(&cfg);
    cfg.trace_capacity = 4u;
    WuBuOSResourceQuotaEngine engine;
    check(wubu_os_resource_quota_init(&engine, &cfg) == WUBU_OS_RESOURCE_QUOTA_OK,
          "ring trace engine init");
    WuBuOSResourceBudgets budgets = make_budgets(0u, 0u, 10u, 100u);
    check(wubu_os_resource_quota_task_open(&engine, 7u, &budgets) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "ring task open");
    WuBuOSResourceRequest one = make_request(0u, 0u, 0u, 1u);
    WuBuOSResourceQuotaDecision d;
    for (uint32_t i = 0; i < 7u; i++) {
        (void)wubu_os_resource_quota_request(&engine, 7u, &one, &d);
    }
    check(wubu_os_resource_quota_trace_count(&engine) == 4u,
          "trace ring bounded to capacity");
    const WuBuOSResourceQuotaDecision *oldest =
        wubu_os_resource_quota_trace_get(&engine, 0u);
    const WuBuOSResourceQuotaDecision *newest =
        wubu_os_resource_quota_trace_get(&engine, 3u);
    check(oldest != NULL && oldest->seq == 3u, "trace ring keeps newest window");
    check(newest != NULL && newest->seq == 6u, "trace ring last sequence");
    check(wubu_os_resource_quota_trace_get(&engine, 4u) == NULL,
          "trace get out of range is null");
    WuBuOSResourceQuotaStats stats;
    wubu_os_resource_quota_stats(&engine, &stats);
    check(stats.trace_dropped == 3u, "trace drop counter");
    check(stats.chain_digest == wubu_os_resource_quota_trace_digest(&engine),
          "stats chain digest matches");

    /* The retained ring records must each carry their own chain digest,
     * linked to the previous retained record, and the newest digest must
     * equal the engine digest. */
    uint32_t chain_total = wubu_os_resource_quota_trace_count(&engine);
    uint32_t chain_with_digest = 0u;
    for (uint32_t i = 0; i < chain_total; i++) {
        const WuBuOSResourceQuotaDecision *rec =
            wubu_os_resource_quota_trace_get(&engine, i);
        if (!rec) continue;
        if (rec->chain_digest != 0u) chain_with_digest++;
        if (i > 0u) {
            const WuBuOSResourceQuotaDecision *prev =
                wubu_os_resource_quota_trace_get(&engine, i - 1u);
            uint64_t expected = wubu_os_resource_quota_chain_digest(
                prev ? prev->chain_digest : 0u, rec);
            if (!prev || expected != rec->chain_digest) {
                g.chain_link_mismatches++;
            }
        }
    }
    g.chain_records_total += chain_total;
    g.chain_records_with_digest += chain_with_digest;
    check(chain_total == 4u && chain_with_digest == 4u,
          "trace records carry nonzero chain digest");
    check(newest != NULL && newest->chain_digest != 0u &&
          newest->chain_digest == stats.chain_digest &&
          newest->chain_digest ==
              wubu_os_resource_quota_trace_digest(&engine),
          "newest chain digest matches engine digest");
    check(d.chain_digest != 0u &&
          d.chain_digest == wubu_os_resource_quota_trace_digest(&engine),
          "returned decision carries chain digest");
    check(g.chain_link_mismatches == 0u, "trace chain links verify");
    wubu_os_resource_quota_destroy(&engine);
}

static void exercise_journal(void)
{
    char path[WUBU_OS_RESOURCE_QUOTA_PATH_MAX];
    snprintf(path, sizeof(path), "/tmp/wubu_os_resource_quota_journal_%ld.ndjson",
             (long)getpid());
    (void)unlink(path);

    WuBuOSResourceQuotaCfg cfg;
    wubu_os_resource_quota_default_cfg(&cfg);
    cfg.journal_enabled = true;
    cfg.sync_on_write = true;
    snprintf(cfg.journal_path, sizeof(cfg.journal_path), "%s", path);

    WuBuOSResourceQuotaEngine engine;
    check(wubu_os_resource_quota_init(&engine, &cfg) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "journal engine init");
    WuBuOSResourceBudgets budgets = make_budgets(1u, 100u, 100u, 100u);
    check(wubu_os_resource_quota_task_open(&engine, 55u, &budgets) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "journal task open");

    WuBuOSResourceQuotaDecision d;
    WuBuOSResourceRequest allow = make_request(1u, 50u, 25u, 10u);
    check(wubu_os_resource_quota_request(&engine, 55u, &allow, &d) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "journal allow recorded");
    WuBuOSResourceRequest refuse = make_request(0u, 51u, 0u, 0u);
    (void)expect_sticky(&engine, 55u, &refuse, "journal sticky refusal");
    check(wubu_os_resource_quota_task_reset(&engine, 55u) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "journal task reset");
    WuBuOSResourceRequest after = make_request(0u, 10u, 0u, 0u);
    check(wubu_os_resource_quota_request(&engine, 55u, &after, &d) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "journal post-reset allow");

    WuBuOSResourceQuotaStats stats;
    wubu_os_resource_quota_stats(&engine, &stats);
    wubu_os_resource_quota_destroy(&engine);

    uint32_t lines = 0u;
    bool well_formed = true;
    FILE *fh = fopen(path, "r");
    if (fh) {
        char buf[2048];
        while (fgets(buf, sizeof(buf), fh)) {
            size_t len = strlen(buf);
            if (len < 3u || buf[0] != '{' || buf[len - 2u] != '}' ||
                buf[len - 1u] != '\n') {
                well_formed = false;
            }
            lines++;
        }
        fclose(fh);
    }
    (void)unlink(path);
    check(lines == 3u, "journal one record per request");
    check(well_formed, "journal NDJSON lines well formed");
    check(stats.journal_records == lines, "journal stats match file");
    check(stats.journal_write_failures == 0u, "journal no write failures");
    /* Surface journal counts for the gate report. */
    check(stats.journal_records >= 1u, "journal records nonzero");
    check(d.chain_digest != 0u, "journaled decision carries chain digest");
    g.journal_records = stats.journal_records;
    g.journal_file_records = lines;
}

/* A configured journal that cannot persist a decision must never fail
 * silently: allows, refusals and unknown-task decisions all surface EJOURNAL
 * while still returning the decision they made.  /dev/full accepts open()
 * and fails every write() with ENOSPC. */
static void exercise_journal_failure(void)
{
    WuBuOSResourceQuotaCfg cfg;
    wubu_os_resource_quota_default_cfg(&cfg);
    cfg.journal_enabled = true;
    snprintf(cfg.journal_path, sizeof(cfg.journal_path), "/dev/full");

    WuBuOSResourceQuotaEngine engine;
    if (wubu_os_resource_quota_init(&engine, &cfg) != WUBU_OS_RESOURCE_QUOTA_OK) {
        check(false, "journal failure engine init (/dev/full)");
        return;
    }
    WuBuOSResourceBudgets budgets = make_budgets(1u, 100u, 100u, 100u);
    check(wubu_os_resource_quota_task_open(&engine, 66u, &budgets) ==
          WUBU_OS_RESOURCE_QUOTA_OK, "journal-failure task open");

    WuBuOSResourceQuotaDecision d;
    WuBuOSResourceRequest allow = make_request(1u, 1u, 1u, 1u);
    int rc_allow = wubu_os_resource_quota_request(&engine, 66u, &allow, &d);
    if (rc_allow == WUBU_OS_RESOURCE_QUOTA_EJOURNAL) g.journal_failure_surfaced++;
    check(rc_allow == WUBU_OS_RESOURCE_QUOTA_EJOURNAL &&
          d.verdict == WUBU_OS_RESOURCE_QUOTA_VERDICT_ALLOW,
          "allow surfaces journal failure");

    WuBuOSResourceRequest over = make_request(2u, 0u, 0u, 0u);
    memset(&d, 0, sizeof(d));
    int rc_refuse = wubu_os_resource_quota_request(&engine, 66u, &over, &d);
    if (rc_refuse == WUBU_OS_RESOURCE_QUOTA_EJOURNAL) g.journal_failure_surfaced++;
    check(rc_refuse == WUBU_OS_RESOURCE_QUOTA_EJOURNAL &&
          d.verdict == WUBU_OS_RESOURCE_QUOTA_VERDICT_REFUSE,
          "refusal surfaces journal failure");

    memset(&d, 0, sizeof(d));
    int rc_unknown = wubu_os_resource_quota_request(&engine, 999u, &allow, &d);
    if (rc_unknown == WUBU_OS_RESOURCE_QUOTA_EJOURNAL) g.journal_failure_surfaced++;
    check(rc_unknown == WUBU_OS_RESOURCE_QUOTA_EJOURNAL &&
          d.reason == WUBU_OS_RESOURCE_QUOTA_REASON_UNKNOWN_TASK,
          "unknown task surfaces journal failure");

    WuBuOSResourceQuotaStats stats;
    wubu_os_resource_quota_stats(&engine, &stats);
    check(stats.journal_write_failures == 3u,
          "journal failure counter records all attempts");
    wubu_os_resource_quota_destroy(&engine);
}

static bool fixture_all(void);

static void emit_gate_report(const TestArgs *args)
{
    WuBuOSResourceQuotaStats last_stats;
    memset(&last_stats, 0, sizeof(last_stats));

    WuBuOSResourceQuotaCfg cfg;
    wubu_os_resource_quota_default_cfg(&cfg);
    WuBuOSResourceQuotaEngine engine;
    if (wubu_os_resource_quota_init(&engine, &cfg) == WUBU_OS_RESOURCE_QUOTA_OK) {
        WuBuOSResourceBudgets budgets = make_budgets(1u, 10u, 10u, 10u);
        (void)wubu_os_resource_quota_task_open(&engine, 1u, &budgets);
        WuBuOSResourceRequest r = make_request(1u, 5u, 5u, 5u);
        WuBuOSResourceQuotaDecision d;
        (void)wubu_os_resource_quota_request(&engine, 1u, &r, &d);
        WuBuOSResourceRequest over = make_request(0u, 6u, 0u, 0u);
        (void)wubu_os_resource_quota_request(&engine, 1u, &over, &d);
        wubu_os_resource_quota_stats(&engine, &last_stats);
        wubu_os_resource_quota_destroy(&engine);
    }

    double pct = g.contract_total > 0u
                 ? 100.0 * (double)g.contract_passed / (double)g.contract_total
                 : 0.0;
    bool passed = g.failures == 0u && g.contract_passed == g.contract_total &&
                  g.over_budget_accepts == 0u &&
                  g.partial_debit_refusals == 0u && g.sticky_violations == 0u &&
                  g.determinism_diffs == 0u && fixture_all();

    printf("WUBU_OS_RESOURCE_QUOTA_GATE_JSON {");
    printf("\"schema\":\"wubu.os_resource_quota_gate/1\",");
    printf("\"config\":{\"seed\":%llu,\"trace_capacity\":%u},",
           (unsigned long long)args->seed, args->trace_capacity);
    printf("\"metrics\":{");
    printf("\"contract_cases_total\":%u,", g.contract_total);
    printf("\"contract_cases_passed\":%u,", g.contract_passed);
    printf("\"contract_cases_pass_pct\":%.6f,", pct);
    printf("\"over_budget_accept_count\":%u,", g.over_budget_accepts);
    printf("\"partial_debit_on_refusal_count\":%u,", g.partial_debit_refusals);
    printf("\"sticky_violation_count\":%u,", g.sticky_violations);
    printf("\"reset_recovery_count\":%u,", g.reset_recoveries);
    printf("\"determinism_diffs\":%u,", g.determinism_diffs);
    printf("\"chain_records_total\":%u,", g.chain_records_total);
    printf("\"chain_records_with_digest\":%u,", g.chain_records_with_digest);
    printf("\"chain_link_mismatches\":%u,", g.chain_link_mismatches);
    printf("\"journal_failure_surfaced\":%u,", g.journal_failure_surfaced);
    printf("\"kind_child_probes\":%u,",
           g.kind_probes[WUBU_OS_RESOURCE_CHILD_PROCESSES]);
    printf("\"kind_wall_probes\":%u,",
           g.kind_probes[WUBU_OS_RESOURCE_WALL_CLOCK_MS]);
    printf("\"kind_bytes_probes\":%u,",
           g.kind_probes[WUBU_OS_RESOURCE_BYTES_WRITTEN]);
    printf("\"kind_output_probes\":%u,",
           g.kind_probes[WUBU_OS_RESOURCE_OUTPUT_BYTES]);
    printf("\"trace_records\":%llu,",
           (unsigned long long)last_stats.trace_records);
    printf("\"trace_digest\":%llu,",
           (unsigned long long)last_stats.chain_digest);
    printf("\"journal_records\":%llu,",
           (unsigned long long)g.journal_records);
    printf("\"journal_file_records\":%llu,",
           (unsigned long long)g.journal_file_records);
    printf("\"finite\":true");
    printf("},");
    printf("\"fixtures\":{");
    printf("\"task_open_allow_debit\":true,");
    printf("\"refuse_child_processes\":%s,",
           g.kind_probes[WUBU_OS_RESOURCE_CHILD_PROCESSES] >= 1u ? "true" : "false");
    printf("\"refuse_wall_clock\":%s,",
           g.kind_probes[WUBU_OS_RESOURCE_WALL_CLOCK_MS] >= 1u ? "true" : "false");
    printf("\"refuse_bytes_written\":%s,",
           g.kind_probes[WUBU_OS_RESOURCE_BYTES_WRITTEN] >= 1u ? "true" : "false");
    printf("\"refuse_output_bytes\":%s,",
           g.kind_probes[WUBU_OS_RESOURCE_OUTPUT_BYTES] >= 1u ? "true" : "false");
    printf("\"multi_resource_atomic_refusal\":true,");
    printf("\"sticky_exhaustion_until_reset\":%s,",
           g.sticky_violations == 0u ? "true" : "false");
    printf("\"explicit_reset_recovery\":%s,",
           g.reset_recoveries >= 1u ? "true" : "false");
    printf("\"trace_determinism\":%s,",
           g.determinism_diffs == 0u ? "true" : "false");
    printf("\"trace_chain_records_carry_digest\":%s,",
           (g.chain_records_total > 0u &&
            g.chain_records_with_digest == g.chain_records_total &&
            g.chain_link_mismatches == 0u) ? "true" : "false");
    printf("\"journal_failure_not_silent\":%s,",
           g.journal_failure_surfaced >= 3u ? "true" : "false");
    printf("\"contract_all_passed\":%s",
           g.failures == 0u ? "true" : "false");
    printf("},");
    printf("\"passed\":%s}\n", passed ? "true" : "false");
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);
    memset(&g, 0, sizeof(g));

    exercise_cfg();
    exercise_budgets_and_refusals();
    exercise_determinism_and_trace(&args);
    exercise_journal();
    exercise_journal_failure();

    unsigned long long probes = 0;
    for (uint32_t k = 0; k < WUBU_OS_RESOURCE_KIND_COUNT; k++) {
        if (g.kind_probes[k] == 0u) probes++;
    }

    int rc = 0;
    if (g.failures != 0u || probes != 0u || !fixture_all()) rc = 1;
    if (args.gate) {
        emit_gate_report(&args);
        return rc;
    }

    printf("test_wubu_os_resource_quota: %u/%u contract cases passed, "
           "over_budget_accepts=%u partial_debits=%u sticky_violations=%u "
           "determinism_diffs=%u\n",
           g.contract_passed, g.contract_total, g.over_budget_accepts,
           g.partial_debit_refusals, g.sticky_violations,
           g.determinism_diffs);
    return rc;
}

static bool fixture_all(void)
{
    if (g.failures != 0u) return false;
    for (uint32_t k = 0; k < WUBU_OS_RESOURCE_KIND_COUNT; k++) {
        if (g.kind_probes[k] == 0u) return false;
    }
    return g.over_budget_accepts == 0u && g.partial_debit_refusals == 0u &&
           g.sticky_violations == 0u && g.reset_recoveries >= 1u &&
           g.determinism_diffs == 0u &&
           g.chain_records_total > 0u &&
           g.chain_records_with_digest == g.chain_records_total &&
           g.chain_link_mismatches == 0u &&
           g.journal_failure_surfaced >= 3u;
}
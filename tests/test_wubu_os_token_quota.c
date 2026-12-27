/*
 * test_wubu_os_token_quota.c -- Contract tests for WuBuOS per-task token and
 * billed-compute accounting.
 *
 * Contract bars:
 *   - a charge within budget is accepted and debits exactly its cost
 *   - a charge that would exceed the remaining budget is denied and debits
 *     nothing
 *   - repeated charges can never pass the caller-supplied limit
 *   - exhaustion stays exhausted until the caller resets it
 *   - billed compute is priced in token-equivalents and overflow is denied
 *   - decisions append a deterministic hash-chained trace
 *
 * Emits a WUBU_OS_TOKEN_QUOTA_GATE_JSON report consumed by
 * scripts/wubu_os_token_quota_gate.py.
 */
#include "wubu_os_token_quota.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                             __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    uint64_t contract_cases_total;
    uint64_t contract_cases_passed;
    uint64_t over_budget_accept_count;
    uint64_t limit_overshoot_count;
    uint64_t determinism_diffs;
    uint64_t trace_entries;
    uint64_t trace_truncations;
    uint8_t  trace_digest[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    bool     fixture_config_validation;
    bool     fixture_charge_within_budget_accepted;
    bool     fixture_over_budget_charge_denied;
    bool     fixture_repeated_charges_bounded;
    bool     fixture_exhaustion_sticky_until_reset;
    bool     fixture_billed_compute_accounted;
    bool     fixture_overflow_denied;
    bool     fixture_preflight_no_mutation;
    bool     fixture_deterministic_decision_trace;
    bool     fixture_trace_bounded;
    bool     fixture_trace_export_deterministic;
    bool     finite;
    bool     passed;
} ContractReport;

static void contract_case(ContractReport *rep, bool condition,
                          const char *name)
{
    rep->contract_cases_total++;
    if (condition) {
        rep->contract_cases_passed++;
        g_pass++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL contract case: %s\n", name);
    }
}

/* Invariant accounting wrapper: every charge attempt updates the bars. */
static int charge_checked(ContractReport *rep, WuBuOSTokenQuota *quota,
                          const char *task_id, WuBuOSTokenCharge charge,
                          WuBuOSTokenDecision *out)
{
    WuBuOSTokenTask before;
    WuBuOSTokenTask after;
    memset(&before, 0, sizeof(before));
    memset(&after, 0, sizeof(after));
    bool have_before =
        wubu_os_token_quota_task(quota, task_id, &before) ==
        WUBU_OS_TOKEN_QUOTA_OK;
    WuBuOSTokenDecision decision;
    memset(&decision, 0, sizeof(decision));
    int rc = wubu_os_token_quota_charge(quota, task_id, &charge, &decision);
    bool have_after =
        wubu_os_token_quota_task(quota, task_id, &after) ==
        WUBU_OS_TOKEN_QUOTA_OK;

    if (decision.verdict != WUBU_OS_TOKEN_VERDICT_ACCEPTED &&
        decision.accepted) {
        rep->over_budget_accept_count++;
    }
    if (decision.accepted) {
        if (rc != WUBU_OS_TOKEN_QUOTA_OK) rep->over_budget_accept_count++;
        if (decision.cost_tokens > decision.remaining_before) {
            rep->over_budget_accept_count++;
        }
    } else {
        if (rc != WUBU_OS_TOKEN_QUOTA_EDENIED) rep->over_budget_accept_count++;
    }
    if (have_before && have_after) {
        if (decision.accepted) {
            if (before.used_cost_tokens > UINT64_MAX - decision.cost_tokens ||
                before.used_cost_tokens + decision.cost_tokens !=
                    after.used_cost_tokens) {
                rep->limit_overshoot_count++;
            }
        } else if (after.used_cost_tokens != before.used_cost_tokens ||
                   after.remaining_tokens != before.remaining_tokens) {
            rep->limit_overshoot_count++;
        }
        if (after.used_cost_tokens > after.budget_tokens) {
            rep->limit_overshoot_count++;
        }
        if (after.remaining_tokens > after.budget_tokens) {
            rep->limit_overshoot_count++;
        }
    }
    if (out != NULL) *out = decision;
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Fixtures                                                                  */
/* ------------------------------------------------------------------------- */

static bool test_config_validation(ContractReport *rep)
{
    WuBuOSTokenQuota quota;
    WuBuOSTokenQuotaConfig bad_tasks = { 0u, 8u, 1u };
    WuBuOSTokenQuotaConfig bad_trace = { 4u, 0u, 1u };
    WuBuOSTokenQuotaConfig cfg = { 4u, 16u, 10u };

    contract_case(rep,
                  wubu_os_token_quota_init(NULL, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_EINVAL,
                  "null quota rejected");
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, NULL) ==
                      WUBU_OS_TOKEN_QUOTA_EINVAL,
                  "null config rejected");
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &bad_tasks) ==
                      WUBU_OS_TOKEN_QUOTA_EINVAL,
                  "zero max_tasks rejected");
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &bad_trace) ==
                      WUBU_OS_TOKEN_QUOTA_EINVAL,
                  "zero max_trace_entries rejected");
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "valid config accepted");

    contract_case(rep,
                  wubu_os_token_quota_add_task(&quota, "", 100u) ==
                      WUBU_OS_TOKEN_QUOTA_EINVAL,
                  "empty task id rejected");
    char long_id[WUBU_OS_TOKEN_QUOTA_TASK_ID_MAX + 2u];
    memset(long_id, 'a', sizeof(long_id) - 1u);
    long_id[sizeof(long_id) - 1u] = '\0';
    contract_case(rep,
                  wubu_os_token_quota_add_task(&quota, long_id, 100u) ==
                      WUBU_OS_TOKEN_QUOTA_EINVAL,
                  "over-long task id rejected");
    contract_case(rep,
                  wubu_os_token_quota_add_task(&quota, "task-a", 100u) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "task creation accepted");
    contract_case(rep,
                  wubu_os_token_quota_add_task(&quota, "task-a", 100u) ==
                      WUBU_OS_TOKEN_QUOTA_EINVAL,
                  "duplicate task id rejected");
    contract_case(rep,
                  wubu_os_token_quota_add_task(&quota, "task-b", 100u) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "second task accepted");
    contract_case(rep,
                  wubu_os_token_quota_add_task(&quota, "task-c", 100u) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "third task accepted");
    contract_case(rep,
                  wubu_os_token_quota_add_task(&quota, "task-d", 100u) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "fourth task accepted");
    contract_case(rep,
                  wubu_os_token_quota_add_task(&quota, "task-e", 100u) ==
                      WUBU_OS_TOKEN_QUOTA_EBOUND,
                  "task table bound enforced");

    WuBuOSTokenCharge charge = { 1u, 1u, 0u };
    WuBuOSTokenDecision decision;
    contract_case(rep,
                  wubu_os_token_quota_charge(&quota, "missing", &charge,
                                             &decision) ==
                      WUBU_OS_TOKEN_QUOTA_ENOTFOUND,
                  "unknown task charge rejected");
    contract_case(rep,
                  wubu_os_token_quota_charge(&quota, "task-a", NULL,
                                             &decision) ==
                      WUBU_OS_TOKEN_QUOTA_EINVAL,
                  "null charge rejected");
    contract_case(rep,
                  wubu_os_token_quota_charge(&quota, "task-a", &charge,
                                             NULL) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "null decision out accepted");

    wubu_os_token_quota_destroy(&quota);
    contract_case(rep,
                  wubu_os_token_quota_trace_count(&quota) == 0u,
                  "destroyed quota reports empty trace");
    return true;
}

static bool test_charge_within_budget(ContractReport *rep)
{
    WuBuOSTokenQuota quota;
    WuBuOSTokenQuotaConfig cfg = { 4u, 32u, 10u };
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "quota init for within-budget fixture");
    wubu_os_token_quota_add_task(&quota, "budgeted", 1000u);

    WuBuOSTokenCharge charge = { 100u, 50u, 2u }; /* 150 + 2*10 = 170 */
    WuBuOSTokenDecision decision;
    int rc = charge_checked(rep, &quota, "budgeted", charge, &decision);

    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_OK,
                  "within-budget charge returns OK");
    contract_case(rep, decision.accepted,
                  "within-budget charge is accepted");
    contract_case(rep, decision.verdict == WUBU_OS_TOKEN_VERDICT_ACCEPTED,
                  "within-budget verdict accepted");
    contract_case(rep, decision.cost_tokens == 170u,
                  "within-budget cost includes billed compute");
    contract_case(rep, decision.remaining_before == 1000u,
                  "remaining_before reflects budget");
    contract_case(rep, decision.remaining_after == 830u,
                  "remaining_after reflects debit");

    WuBuOSTokenTask task;
    contract_case(rep,
                  wubu_os_token_quota_task(&quota, "budgeted", &task) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "task lookup after charge");
    contract_case(rep, task.used_tokens == 150u,
                  "used_tokens tracks prompt plus completion");
    contract_case(rep, task.used_compute_units == 2u,
                  "used_compute_units tracks raw compute");
    contract_case(rep, task.used_cost_tokens == 170u,
                  "used_cost_tokens tracks billed total");
    contract_case(rep, task.remaining_tokens == 830u,
                  "task remaining matches decision");
    contract_case(rep, !task.exhausted, "task not exhausted mid-budget");

    wubu_os_token_quota_destroy(&quota);
    return rep->over_budget_accept_count == 0u &&
           rep->limit_overshoot_count == 0u;
}

static bool test_over_budget_denied(ContractReport *rep)
{
    WuBuOSTokenQuota quota;
    WuBuOSTokenQuotaConfig cfg = { 4u, 32u, 0u };
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "quota init for denial fixture");
    wubu_os_token_quota_add_task(&quota, "small", 100u);

    WuBuOSTokenCharge over = { 101u, 0u, 0u };
    WuBuOSTokenDecision decision;
    int rc = charge_checked(rep, &quota, "small", over, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_EDENIED,
                  "over-budget charge returns denied");
    contract_case(rep, !decision.accepted,
                  "over-budget charge is not accepted");
    contract_case(rep,
                  decision.verdict ==
                      WUBU_OS_TOKEN_VERDICT_DENIED_OVER_BUDGET,
                  "over-budget verdict is over_budget");
    contract_case(rep, decision.remaining_after == 100u,
                  "over-budget denial leaves remaining untouched");

    WuBuOSTokenTask task;
    wubu_os_token_quota_task(&quota, "small", &task);
    contract_case(rep, task.used_cost_tokens == 0u,
                  "over-budget denial debits nothing");
    contract_case(rep, task.denied_charges == 1u,
                  "denied charge counter increments");
    contract_case(rep, task.exhausted == false,
                  "denied over-budget charge does not exhaust task");

    WuBuOSTokenCharge exact = { 100u, 0u, 0u };
    rc = charge_checked(rep, &quota, "small", exact, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_OK && decision.accepted,
                  "exact remaining charge accepted");
    contract_case(rep, decision.remaining_after == 0u,
                  "exact charge drains remaining to zero");
    wubu_os_token_quota_task(&quota, "small", &task);
    contract_case(rep, task.exhausted,
                  "task exhausted when remaining reaches zero");

    wubu_os_token_quota_destroy(&quota);
    return rep->over_budget_accept_count == 0u &&
           rep->limit_overshoot_count == 0u;
}

static bool test_repeated_charges_bounded(ContractReport *rep)
{
    WuBuOSTokenQuota quota;
    WuBuOSTokenQuotaConfig cfg = { 2u, 64u, 0u };
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "quota init for repeated-charge fixture");
    wubu_os_token_quota_add_task(&quota, "loop", 100u);

    WuBuOSTokenCharge charge = { 30u, 0u, 0u };
    uint64_t accepted = 0u;
    uint64_t denied = 0u;
    for (unsigned i = 0; i < 10u; i++) {
        WuBuOSTokenDecision decision;
        int rc = charge_checked(rep, &quota, "loop", charge, &decision);
        if (rc == WUBU_OS_TOKEN_QUOTA_OK && decision.accepted) {
            accepted++;
        } else if (rc == WUBU_OS_TOKEN_QUOTA_EDENIED && !decision.accepted) {
            denied++;
        }
    }

    WuBuOSTokenTask task;
    wubu_os_token_quota_task(&quota, "loop", &task);
    contract_case(rep, accepted == 3u,
                  "repeated charges accept exactly three 30-token charges");
    contract_case(rep, denied == 7u,
                  "remaining repeated charges are denied");
    contract_case(rep, task.used_cost_tokens == 90u,
                  "repeated charges never pass the limit");
    contract_case(rep, task.remaining_tokens == 10u,
                  "remaining reflects unused budget");
    contract_case(rep, task.accepted_charges == 3u,
                  "accepted charge counter matches");
    contract_case(rep, task.denied_charges == 7u,
                  "denied charge counter matches");

    WuBuOSTokenCharge remainder = { 10u, 0u, 0u };
    WuBuOSTokenDecision decision;
    int rc = charge_checked(rep, &quota, "loop", remainder, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_OK &&
                           decision.remaining_after == 0u,
                  "exact remainder accepted and exhausts");
    wubu_os_token_quota_task(&quota, "loop", &task);
    contract_case(rep, task.exhausted && task.used_cost_tokens == 100u,
                  "task exhausted at exact budget");
    contract_case(rep, task.used_cost_tokens <= task.budget_tokens,
                  "used never exceeds budget");

    wubu_os_token_quota_destroy(&quota);
    return rep->over_budget_accept_count == 0u &&
           rep->limit_overshoot_count == 0u;
}

static bool test_exhaustion_sticky_until_reset(ContractReport *rep)
{
    WuBuOSTokenQuota quota;
    WuBuOSTokenQuotaConfig cfg = { 2u, 32u, 0u };
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "quota init for exhaustion fixture");
    wubu_os_token_quota_add_task(&quota, "exhaust", 50u);

    WuBuOSTokenCharge drain = { 50u, 0u, 0u };
    WuBuOSTokenDecision decision;
    charge_checked(rep, &quota, "exhaust", drain, &decision);

    WuBuOSTokenCharge zero = { 0u, 0u, 0u };
    int rc = charge_checked(rep, &quota, "exhaust", zero, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_EDENIED &&
                           !decision.accepted &&
                           decision.verdict ==
                               WUBU_OS_TOKEN_VERDICT_DENIED_EXHAUSTED,
                  "exhausted task denies even a zero-cost charge");

    WuBuOSTokenCharge tiny = { 1u, 0u, 0u };
    rc = charge_checked(rep, &quota, "exhaust", tiny, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_EDENIED &&
                           decision.verdict ==
                               WUBU_OS_TOKEN_VERDICT_DENIED_EXHAUSTED,
                  "exhausted task continues denying charges");

    WuBuOSTokenTask task;
    wubu_os_token_quota_task(&quota, "exhaust", &task);
    contract_case(rep, task.exhausted,
                  "exhaustion flag remains set before reset");

    WuBuOSTokenDecision reset_decision;
    rc = wubu_os_token_quota_reset(&quota, "exhaust", 75u, &reset_decision);
    contract_case(rep,
                  rc == WUBU_OS_TOKEN_QUOTA_OK &&
                      reset_decision.verdict ==
                          WUBU_OS_TOKEN_VERDICT_RESET,
                  "caller reset succeeds");
    wubu_os_token_quota_task(&quota, "exhaust", &task);
    contract_case(rep, !task.exhausted && task.remaining_tokens == 75u &&
                           task.used_cost_tokens == 0u,
                  "reset clears exhaustion and usage with new budget");

    WuBuOSTokenCharge after_reset = { 75u, 0u, 0u };
    rc = charge_checked(rep, &quota, "exhaust", after_reset, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_OK && decision.accepted &&
                           decision.remaining_after == 0u,
                  "charge accepted again after reset");

    wubu_os_token_quota_destroy(&quota);
    return rep->over_budget_accept_count == 0u &&
           rep->limit_overshoot_count == 0u;
}

static bool test_billed_compute(ContractReport *rep)
{
    WuBuOSTokenQuota quota;
    WuBuOSTokenQuotaConfig cfg = { 4u, 32u, 25u };
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "quota init for billed-compute fixture");
    wubu_os_token_quota_add_task(&quota, "compute", 100u);

    WuBuOSTokenCharge charge = { 0u, 0u, 4u }; /* 4 * 25 = 100 tokens */
    WuBuOSTokenDecision decision;
    int rc = charge_checked(rep, &quota, "compute", charge, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_OK && decision.accepted,
                  "compute-only charge accepted within budget");
    contract_case(rep, decision.cost_tokens == 100u,
                  "compute priced in token-equivalents");
    contract_case(rep, decision.remaining_after == 0u,
                  "compute charge drains token budget");

    WuBuOSTokenTask task;
    wubu_os_token_quota_task(&quota, "compute", &task);
    contract_case(rep, task.used_tokens == 0u &&
                           task.used_compute_units == 4u &&
                           task.used_cost_tokens == 100u,
                  "task separates raw tokens from billed compute");
    contract_case(rep, task.exhausted,
                  "compute charge can exhaust task");

    wubu_os_token_quota_destroy(&quota);
    return rep->over_budget_accept_count == 0u &&
           rep->limit_overshoot_count == 0u;
}

static bool test_overflow_denied(ContractReport *rep)
{
    WuBuOSTokenQuota quota;
    WuBuOSTokenQuotaConfig cfg = { 4u, 32u, UINT64_MAX };
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "quota init for overflow fixture");
    wubu_os_token_quota_add_task(&quota, "huge", UINT64_MAX);

    WuBuOSTokenCharge overflow_tokens = { UINT64_MAX, 1u, 0u };
    WuBuOSTokenDecision decision;
    int rc = charge_checked(rep, &quota, "huge", overflow_tokens, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_EDENIED &&
                           !decision.accepted &&
                           decision.verdict ==
                               WUBU_OS_TOKEN_VERDICT_DENIED_OVER_BUDGET,
                  "token sum overflow is denied");
    contract_case(rep, decision.remaining_after == UINT64_MAX,
                  "token overflow does not debit");

    WuBuOSTokenCharge overflow_compute = { 0u, 0u, 2u };
    rc = charge_checked(rep, &quota, "huge", overflow_compute, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_EDENIED &&
                           !decision.accepted,
                  "compute multiplication overflow is denied");
    contract_case(rep, decision.remaining_after == UINT64_MAX,
                  "compute overflow does not debit");

    WuBuOSTokenTask task;
    wubu_os_token_quota_task(&quota, "huge", &task);
    contract_case(rep, task.used_cost_tokens == 0u,
                  "overflow attempts leave used at zero");

    wubu_os_token_quota_destroy(&quota);
    return rep->over_budget_accept_count == 0u &&
           rep->limit_overshoot_count == 0u;
}

static bool test_preflight_no_mutation(ContractReport *rep)
{
    WuBuOSTokenQuota quota;
    WuBuOSTokenQuotaConfig cfg = { 2u, 16u, 0u };
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "quota init for preflight fixture");
    wubu_os_token_quota_add_task(&quota, "pre", 100u);

    uint64_t trace_before = wubu_os_token_quota_trace_count(&quota);
    uint8_t digest_before[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    uint8_t digest_after[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    wubu_os_token_quota_trace_digest(&quota, digest_before);

    WuBuOSTokenCharge fits = { 60u, 0u, 0u };
    WuBuOSTokenDecision decision;
    int rc = wubu_os_token_quota_preflight(&quota, "pre", &fits, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_OK && decision.accepted &&
                           decision.remaining_after == 100u,
                  "preflight reports accepted without debiting");

    WuBuOSTokenCharge over = { 160u, 0u, 0u };
    rc = wubu_os_token_quota_preflight(&quota, "pre", &over, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_OK && !decision.accepted &&
                           decision.verdict ==
                               WUBU_OS_TOKEN_VERDICT_DENIED_OVER_BUDGET,
                  "preflight reports over-budget denial");

    WuBuOSTokenTask task;
    wubu_os_token_quota_task(&quota, "pre", &task);
    wubu_os_token_quota_trace_digest(&quota, digest_after);
    contract_case(rep, task.remaining_tokens == 100u &&
                           task.used_cost_tokens == 0u,
                  "preflight leaves task state untouched");
    contract_case(rep,
                  wubu_os_token_quota_trace_count(&quota) == trace_before &&
                      memcmp(digest_before, digest_after,
                             sizeof(digest_before)) == 0,
                  "preflight leaves decision trace untouched");

    rc = charge_checked(rep, &quota, "pre", fits, &decision);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_OK &&
                           decision.remaining_after == 40u,
                  "post-preflight charge debits normally");

    wubu_os_token_quota_destroy(&quota);
    return rep->over_budget_accept_count == 0u &&
           rep->limit_overshoot_count == 0u;
}

static void run_deterministic_sequence(WuBuOSTokenQuota *quota)
{
    WuBuOSTokenQuotaConfig cfg = { 4u, 64u, 7u };
    wubu_os_token_quota_init(quota, &cfg);
    wubu_os_token_quota_add_task(quota, "trace-task", 500u);

    WuBuOSTokenCharge c1 = { 120u, 30u, 2u };
    WuBuOSTokenCharge c2 = { 400u, 0u, 0u };
    WuBuOSTokenCharge c3 = { 300u, 0u, 0u };
    WuBuOSTokenCharge c4 = { 0u, 0u, 1u };
    WuBuOSTokenDecision d;
    wubu_os_token_quota_charge(quota, "trace-task", &c1, &d);
    wubu_os_token_quota_charge(quota, "trace-task", &c2, &d);
    wubu_os_token_quota_charge(quota, "trace-task", &c3, &d);
    wubu_os_token_quota_reset(quota, "trace-task", 200u, &d);
    wubu_os_token_quota_charge(quota, "trace-task", &c4, &d);
}

static bool test_trace_determinism(ContractReport *rep)
{
    WuBuOSTokenQuota a;
    WuBuOSTokenQuota b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    run_deterministic_sequence(&a);
    run_deterministic_sequence(&b);

    size_t count_a = wubu_os_token_quota_trace_count(&a);
    size_t count_b = wubu_os_token_quota_trace_count(&b);
    contract_case(rep, count_a > 0u && count_a == count_b,
                  "replays produce equal trace counts");

    size_t diffs = 0u;
    for (size_t i = 0; i < count_a && i < count_b; i++) {
        const WuBuOSTokenTraceEntry *ea =
            wubu_os_token_quota_trace_entry(&a, i);
        const WuBuOSTokenTraceEntry *eb =
            wubu_os_token_quota_trace_entry(&b, i);
        if (ea == NULL || eb == NULL ||
            memcmp(ea, eb, sizeof(*ea)) != 0) {
            diffs++;
        }
    }
    rep->determinism_diffs += diffs;
    contract_case(rep, diffs == 0u,
                  "replays produce byte-identical trace entries");

    uint8_t digest_a[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    uint8_t digest_b[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    wubu_os_token_quota_trace_digest(&a, digest_a);
    wubu_os_token_quota_trace_digest(&b, digest_b);
    if (memcmp(digest_a, digest_b, sizeof(digest_a)) != 0) diffs++;
    contract_case(rep, memcmp(digest_a, digest_b, sizeof(digest_a)) == 0u,
                  "replays produce identical final trace digest");
    rep->determinism_diffs +=
        (memcmp(digest_a, digest_b, sizeof(digest_a)) == 0u) ? 0u : 1u;

    bool seq_ok = true;
    for (size_t i = 0; i < count_a; i++) {
        const WuBuOSTokenTraceEntry *ea =
            wubu_os_token_quota_trace_entry(&a, i);
        if (ea == NULL || ea->seq != (uint64_t)i) seq_ok = false;
    }
    contract_case(rep, seq_ok, "trace sequence numbers are contiguous");
    rep->trace_entries = count_a;
    memcpy(rep->trace_digest, digest_a, sizeof(digest_a));

    wubu_os_token_quota_destroy(&a);
    wubu_os_token_quota_destroy(&b);
    return rep->determinism_diffs == 0u;
}

static bool test_trace_bounded(ContractReport *rep)
{
    WuBuOSTokenQuota quota;
    WuBuOSTokenQuotaConfig cfg = { 2u, 3u, 0u };
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "quota init for bounded-trace fixture");
    wubu_os_token_quota_add_task(&quota, "bounded", 100u);
    WuBuOSTokenCharge charge = { 10u, 0u, 0u };
    WuBuOSTokenDecision decision;
    charge_checked(rep, &quota, "bounded", charge, &decision);
    charge_checked(rep, &quota, "bounded", charge, &decision);

    uint8_t digest_after_three[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    wubu_os_token_quota_trace_digest(&quota, digest_after_three);
    charge_checked(rep, &quota, "bounded", charge, &decision);
    uint8_t digest_after_four[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    wubu_os_token_quota_trace_digest(&quota, digest_after_four);

    contract_case(rep,
                  wubu_os_token_quota_trace_count(&quota) == 3u,
                  "stored trace respects configured capacity");
    contract_case(rep, quota.trace_truncated,
                  "trace overflow is flagged");
    contract_case(rep,
                  memcmp(digest_after_three, digest_after_four,
                         sizeof(digest_after_three)) != 0,
                  "chained digest still advances after trace capacity");
    rep->trace_truncations += quota.trace_truncated ? 1u : 0u;

    wubu_os_token_quota_destroy(&quota);
    return rep->over_budget_accept_count == 0u &&
           rep->limit_overshoot_count == 0u;
}

static bool test_trace_export_deterministic(ContractReport *rep)
{
    WuBuOSTokenQuota quota;
    WuBuOSTokenQuotaConfig cfg = { 2u, 16u, 0u };
    contract_case(rep,
                  wubu_os_token_quota_init(&quota, &cfg) ==
                      WUBU_OS_TOKEN_QUOTA_OK,
                  "quota init for export fixture");
    wubu_os_token_quota_add_task(&quota, "task-export", 100u);
    WuBuOSTokenCharge fits = { 25u, 0u, 0u };
    WuBuOSTokenCharge over = { 80u, 0u, 0u };
    WuBuOSTokenDecision decision;
    charge_checked(rep, &quota, "task-export", fits, &decision);
    charge_checked(rep, &quota, "task-export", over, &decision);
    wubu_os_token_quota_reset(&quota, "task-export", 100u, &decision);

    size_t needed = 0u;
    int rc = wubu_os_token_quota_export_trace(&quota, NULL, 0u, &needed);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_EBOUND && needed > 1u,
                  "export reports required size when buffer is null");

    char *buf = (char *)malloc(needed);
    contract_case(rep, buf != NULL, "export buffer allocation");
    if (buf == NULL) {
        wubu_os_token_quota_destroy(&quota);
        return false;
    }
    size_t written = 0u;
    rc = wubu_os_token_quota_export_trace(&quota, buf, needed, &written);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_OK && written == needed,
                  "export succeeds at reported size");

    char tiny[8];
    rc = wubu_os_token_quota_export_trace(&quota, tiny, sizeof(tiny),
                                          &written);
    contract_case(rep, rc == WUBU_OS_TOKEN_QUOTA_EBOUND,
                  "export refuses undersized buffer");

    contract_case(rep,
                  strstr(buf, "\"schema\":\"wubu.os_token_quota_trace\"") !=
                      NULL,
                  "export carries trace schema");
    contract_case(rep,
                  strstr(buf, "\"task_id_sha256\":\"") != NULL,
                  "export uses task id digests");
    contract_case(rep, strstr(buf, "task-export") == NULL,
                  "export never leaks raw task id");
    contract_case(rep,
                  strstr(buf, "\"denied_over_budget\"") != NULL &&
                      strstr(buf, "\"accepted\"") != NULL &&
                      strstr(buf, "\"reset\"") != NULL,
                  "export includes accepted, denied and reset decisions");

    char *buf2 = (char *)malloc(needed);
    contract_case(rep, buf2 != NULL, "second export buffer allocation");
    if (buf2 != NULL) {
        size_t written2 = 0u;
        rc = wubu_os_token_quota_export_trace(&quota, buf2, needed,
                                              &written2);
        contract_case(rep,
                      rc == WUBU_OS_TOKEN_QUOTA_OK &&
                          written2 == needed &&
                          memcmp(buf, buf2, needed) == 0,
                      "export is byte-deterministic across calls");
        free(buf2);
    }

    free(buf);
    wubu_os_token_quota_destroy(&quota);
    return rep->over_budget_accept_count == 0u &&
           rep->limit_overshoot_count == 0u;
}

/* ------------------------------------------------------------------------- */
/* Gate report                                                               */
/* ------------------------------------------------------------------------- */

static void emit_gate_json(FILE *f, const ContractReport *rep)
{
    char digest_hex[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES * 2u + 1u];
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES; i++) {
        digest_hex[i * 2u] = hex[(rep->trace_digest[i] >> 4) & 0x0Fu];
        digest_hex[i * 2u + 1u] = hex[rep->trace_digest[i] & 0x0Fu];
    }
    digest_hex[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES * 2u] = '\0';

    double pct = rep->contract_cases_total
                     ? 100.0 * (double)rep->contract_cases_passed /
                           (double)rep->contract_cases_total
                     : 0.0;
    fprintf(f, "{\"schema\":\"wubu.os_token_quota_gate\",");
    fprintf(f, "\"metrics\":{");
    fprintf(f, "\"contract_cases_total\":%llu,",
            (unsigned long long)rep->contract_cases_total);
    fprintf(f, "\"contract_cases_passed\":%.17g,",
            isfinite(pct) ? pct : 0.0);
    fprintf(f, "\"contract_cases_passed_count\":%llu,",
            (unsigned long long)rep->contract_cases_passed);
    fprintf(f, "\"over_budget_accept_count\":%llu,",
            (unsigned long long)rep->over_budget_accept_count);
    fprintf(f, "\"limit_overshoot_count\":%llu,",
            (unsigned long long)rep->limit_overshoot_count);
    fprintf(f, "\"determinism_diffs\":%llu,",
            (unsigned long long)rep->determinism_diffs);
    fprintf(f, "\"trace_entries\":%llu,",
            (unsigned long long)rep->trace_entries);
    fprintf(f, "\"trace_truncations\":%llu,",
            (unsigned long long)rep->trace_truncations);
    fprintf(f, "\"trace_digest_hex\":\"%s\",", digest_hex);
    fprintf(f, "\"finite\":%s},", rep->finite ? "true" : "false");
    fprintf(f, "\"fixtures\":{");
    fprintf(f, "\"config_validation\":%s,",
            rep->fixture_config_validation ? "true" : "false");
    fprintf(f, "\"charge_within_budget_accepted\":%s,",
            rep->fixture_charge_within_budget_accepted ? "true" : "false");
    fprintf(f, "\"over_budget_charge_denied\":%s,",
            rep->fixture_over_budget_charge_denied ? "true" : "false");
    fprintf(f, "\"repeated_charges_bounded\":%s,",
            rep->fixture_repeated_charges_bounded ? "true" : "false");
    fprintf(f, "\"exhaustion_sticky_until_reset\":%s,",
            rep->fixture_exhaustion_sticky_until_reset ? "true" : "false");
    fprintf(f, "\"billed_compute_accounted\":%s,",
            rep->fixture_billed_compute_accounted ? "true" : "false");
    fprintf(f, "\"overflow_denied\":%s,",
            rep->fixture_overflow_denied ? "true" : "false");
    fprintf(f, "\"preflight_no_mutation\":%s,",
            rep->fixture_preflight_no_mutation ? "true" : "false");
    fprintf(f, "\"deterministic_decision_trace\":%s,",
            rep->fixture_deterministic_decision_trace ? "true" : "false");
    fprintf(f, "\"trace_bounded\":%s,",
            rep->fixture_trace_bounded ? "true" : "false");
    fprintf(f, "\"trace_export_deterministic\":%s},",
            rep->fixture_trace_export_deterministic ? "true" : "false");
    fprintf(f, "\"passed\":%s}\n", rep->passed ? "true" : "false");
}

int main(int argc, char **argv)
{
    bool gate = false;
    const char *json_out = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) gate = true;
        else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_out = argv[++i];
        }
    }

    ContractReport rep;
    memset(&rep, 0, sizeof(rep));

    rep.fixture_config_validation = test_config_validation(&rep);
    rep.fixture_charge_within_budget_accepted =
        test_charge_within_budget(&rep);
    rep.fixture_over_budget_charge_denied = test_over_budget_denied(&rep);
    rep.fixture_repeated_charges_bounded =
        test_repeated_charges_bounded(&rep);
    rep.fixture_exhaustion_sticky_until_reset =
        test_exhaustion_sticky_until_reset(&rep);
    rep.fixture_billed_compute_accounted = test_billed_compute(&rep);
    rep.fixture_overflow_denied = test_overflow_denied(&rep);
    rep.fixture_preflight_no_mutation = test_preflight_no_mutation(&rep);
    rep.fixture_deterministic_decision_trace = test_trace_determinism(&rep);
    rep.fixture_trace_bounded = test_trace_bounded(&rep);
    rep.fixture_trace_export_deterministic =
        test_trace_export_deterministic(&rep);

    rep.finite = rep.contract_cases_total > 0u;
    rep.passed = rep.finite &&
                 rep.contract_cases_passed == rep.contract_cases_total &&
                 rep.over_budget_accept_count == 0u &&
                 rep.limit_overshoot_count == 0u &&
                 rep.determinism_diffs == 0u &&
                 rep.fixture_config_validation &&
                 rep.fixture_charge_within_budget_accepted &&
                 rep.fixture_over_budget_charge_denied &&
                 rep.fixture_repeated_charges_bounded &&
                 rep.fixture_exhaustion_sticky_until_reset &&
                 rep.fixture_billed_compute_accounted &&
                 rep.fixture_overflow_denied &&
                 rep.fixture_preflight_no_mutation &&
                 rep.fixture_deterministic_decision_trace &&
                 rep.fixture_trace_bounded &&
                 rep.fixture_trace_export_deterministic;

    double pct = rep.contract_cases_total
                     ? 100.0 * (double)rep.contract_cases_passed /
                           (double)rep.contract_cases_total
                     : 0.0;
    printf("=== WuBuOS token quota ===\n");
    printf("contract cases: %llu/%llu (%.2f%%)\n",
           (unsigned long long)rep.contract_cases_passed,
           (unsigned long long)rep.contract_cases_total, pct);
    printf("over_budget_accept=%llu limit_overshoot=%llu "
           "determinism_diffs=%llu\n",
           (unsigned long long)rep.over_budget_accept_count,
           (unsigned long long)rep.limit_overshoot_count,
           (unsigned long long)rep.determinism_diffs);
    printf("checks: pass=%d fail=%d\n", g_pass, g_fail);

    if (gate || json_out) {
        printf("WUBU_OS_TOKEN_QUOTA_GATE_JSON ");
        emit_gate_json(stdout, &rep);
        if (json_out) {
            FILE *f = fopen(json_out, "w");
            if (f) {
                emit_gate_json(f, &rep);
                fclose(f);
            } else {
                fprintf(stderr, "FAIL: cannot write %s\n", json_out);
                g_fail++;
            }
        }
    }

    return (g_fail == 0 && rep.passed) ? 0 : 1;
}

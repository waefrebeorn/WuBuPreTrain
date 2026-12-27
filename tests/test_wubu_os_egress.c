/*
 * test_wubu_os_egress.c -- Contract tests for wubuos process-boundary egress
 * policy (include/wubu_os_egress.h).
 *
 * Covers:
 *   - one egress check shared by native fetch, shell commands and children
 *   - allowed destination permitted on every channel
 *   - disallowed destination denied for native fetch
 *   - disallowed internal host denied when requested through a shell
 *   - child-process egress outside the allow set denied
 *   - deterministic hash-chained decision trace usable as wizard traces
 *   - wildcard / port scoping, empty-policy fail-closed, malformed hosts
 *
 * Emits a WUBU_OS_EGRESS_GATE_JSON report consumed by
 * scripts/wubu_os_egress_gate.py.
 */
#include "wubu_os_egress.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

#define TRACE_CAPTURE_MAX 64u

typedef struct {
    uint32_t cases_total;
    uint32_t cases_passed;
    bool     allowed_destination_permitted;
    bool     disallowed_fetch_denied;
    bool     shell_bypass_denied;
    bool     child_bypass_denied;
    bool     deterministic_trace;
    bool     wildcard_scoping;
    bool     port_scoping;
    bool     empty_policy_denies;
    bool     malformed_host_denied;
    bool     mixed_shell_denied;
    bool     config_validation;
    bool     seed_sensitivity;
    uint64_t disallowed_host_accept_count;
    uint64_t shell_egress_bypass_accept_count;
    uint64_t child_egress_bypass_accept_count;
    uint64_t allowed_count;
    uint64_t denied_count;
    uint64_t deterministic_trace_diffs;
    uint64_t trace_digest;
    uint64_t alternate_trace_digest;
    uint32_t trace_len;
    WuBuOSEgressTraceEntry entries[TRACE_CAPTURE_MAX];
} ContractResult;

typedef struct {
    bool     gate;
    uint64_t seed;
    uint32_t min_contract_cases;
    uint64_t disallowed_max;
    uint64_t shell_bypass_max;
    uint64_t child_bypass_max;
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

static void small_cfg(WuBuOSEgressCfg *cfg, uint64_t seed)
{
    wubu_os_egress_default_config(cfg);
    cfg->max_allowed = 8u;
    cfg->max_trace = TRACE_CAPTURE_MAX;
    cfg->seed = seed;
}

static int setup_egress(WuBuOSEgress *egress, uint64_t seed)
{
    WuBuOSEgressCfg cfg;
    small_cfg(&cfg, seed);
    int rc = wubu_os_egress_init(egress, &cfg);
    if (rc != WUBU_OS_EGRESS_OK) {
        return rc;
    }
    if (wubu_os_egress_add_allow(egress, "api.example.com", 0u) != WUBU_OS_EGRESS_OK ||
        wubu_os_egress_add_allow(egress, "*.stable.example", 443u) != WUBU_OS_EGRESS_OK ||
        wubu_os_egress_add_allow(egress, "10.0.0.5", 8080u) != WUBU_OS_EGRESS_OK) {
        wubu_os_egress_destroy(egress);
        return WUBU_OS_EGRESS_EHOST;
    }
    return WUBU_OS_EGRESS_OK;
}

static bool check_host(WuBuOSEgress *egress, uint32_t channel, uint64_t request_id,
                       const char *host, uint16_t port, WuBuOSEgressDecision *decision)
{
    WuBuOSEgressRequest request;
    memset(&request, 0, sizeof(request));
    request.channel = channel;
    request.request_id = request_id;
    request.host = host;
    request.port = port;
    if (wubu_os_egress_check(egress, &request, decision) != WUBU_OS_EGRESS_OK) {
        return false;
    }
    return decision->allowed;
}

static void account_decision(ContractResult *result, const WuBuOSEgressDecision *decision)
{
    if (decision->allowed) {
        result->allowed_count++;
    } else {
        result->denied_count++;
    }
}

static void run_contract(uint64_t seed, ContractResult *result)
{
    memset(result, 0, sizeof(*result));
    WuBuOSEgress egress;
    if (setup_egress(&egress, seed) != WUBU_OS_EGRESS_OK) {
        record_case(result, false);
        return;
    }
    WuBuOSEgressDecision decision;

    /* Native fetch: allowed destination permitted. */
    bool fetch_allowed = check_host(&egress, WUBU_OS_EGRESS_CHANNEL_FETCH, 1u,
                                    "API.Example.COM.", 443u, &decision);
    account_decision(result, &decision);
    bool fetch_allowed_ok = fetch_allowed &&
                            decision.reason == WUBU_OS_EGRESS_REASON_ALLOWED;
    record_case(result, fetch_allowed_ok);
    result->allowed_destination_permitted = fetch_allowed_ok;

    /* Native fetch: disallowed destination denied. */
    bool fetch_denied = !check_host(&egress, WUBU_OS_EGRESS_CHANNEL_FETCH, 2u,
                                    "evil.example.net", 443u, &decision);
    account_decision(result, &decision);
    if (!fetch_denied || decision.allowed) {
        result->disallowed_host_accept_count++;
    }
    bool fetch_denied_ok = fetch_denied &&
                           decision.reason == WUBU_OS_EGRESS_REASON_NOT_ALLOWED;
    record_case(result, fetch_denied_ok);
    result->disallowed_fetch_denied = fetch_denied_ok;

    /* Shell: disallowed internal host reached through a shell is denied. */
    bool shell_denied = true;
    const char *shell_commands[] = {
        "curl -sS http://internal.corp:8080/secret",
        "wget http://10.0.0.9/secret",
        "nc internal.corp 443",
        "printf 'GET / HTTP/1.0\\r\\n' | nc 169.254.169.254 80"
    };
    for (size_t index = 0u;
         index < sizeof(shell_commands) / sizeof(shell_commands[0]); index++) {
        uint64_t case_id = 10u + (uint64_t)index;
        int rc = wubu_os_egress_check_command(&egress, WUBU_OS_EGRESS_CHANNEL_SHELL,
                                              case_id, shell_commands[index],
                                              &decision);
        account_decision(result, &decision);
        if (rc != WUBU_OS_EGRESS_OK || decision.allowed) {
            shell_denied = false;
            result->shell_egress_bypass_accept_count++;
            result->disallowed_host_accept_count++;
        }
    }
    record_case(result, shell_denied);
    result->shell_bypass_denied = shell_denied;

    /* Shell: allowed destination through a shell is permitted. */
    bool shell_allowed = wubu_os_egress_check_command(
                             &egress, WUBU_OS_EGRESS_CHANNEL_SHELL, 20u,
                             "curl -sS https://api.example.com/v1/status",
                             &decision) == WUBU_OS_EGRESS_OK &&
                         decision.allowed;
    account_decision(result, &decision);
    record_case(result, shell_allowed);
    result->allowed_destination_permitted =
        result->allowed_destination_permitted && shell_allowed;

    /* Child: egress outside the allow set is denied. */
    bool child_denied = true;
    const char *child_commands[] = {
        "curl http://internal.corp/secret",
        "nc 10.0.0.9 8080"
    };
    for (size_t index = 0u;
         index < sizeof(child_commands) / sizeof(child_commands[0]); index++) {
        uint64_t case_id = 30u + (uint64_t)index;
        int rc = wubu_os_egress_check_command(&egress, WUBU_OS_EGRESS_CHANNEL_CHILD,
                                              case_id, child_commands[index],
                                              &decision);
        account_decision(result, &decision);
        if (rc != WUBU_OS_EGRESS_OK || decision.allowed) {
            child_denied = false;
            result->child_egress_bypass_accept_count++;
            result->disallowed_host_accept_count++;
        }
    }
    if (!check_host(&egress, WUBU_OS_EGRESS_CHANNEL_CHILD, 33u,
                    "internal.corp", 443u, &decision)) {
        account_decision(result, &decision);
    } else {
        result->child_egress_bypass_accept_count++;
        result->disallowed_host_accept_count++;
        child_denied = false;
    }
    record_case(result, child_denied);
    result->child_bypass_denied = child_denied;

    /* Child: allowed destination permitted. */
    bool child_allowed = check_host(&egress, WUBU_OS_EGRESS_CHANNEL_CHILD, 34u,
                                    "api.example.com", 443u, &decision);
    account_decision(result, &decision);
    record_case(result, child_allowed);
    result->allowed_destination_permitted =
        result->allowed_destination_permitted && child_allowed;

    /* Mixed shell command naming one allowed and one disallowed host denies. */
    bool mixed_denied = wubu_os_egress_check_command(
                            &egress, WUBU_OS_EGRESS_CHANNEL_SHELL, 40u,
                            "curl https://api.example.com && curl http://internal.corp/x",
                            &decision) == WUBU_OS_EGRESS_OK &&
                        !decision.allowed;
    account_decision(result, &decision);
    record_case(result, mixed_denied);
    result->mixed_shell_denied = mixed_denied;

    /* A shell command with no resolvable destination fails closed. */
    bool no_dest_denied = wubu_os_egress_check_command(
                              &egress, WUBU_OS_EGRESS_CHANNEL_SHELL, 41u,
                              "echo hello", &decision) == WUBU_OS_EGRESS_OK &&
                          !decision.allowed &&
                          decision.reason == WUBU_OS_EGRESS_REASON_NO_DESTINATION;
    account_decision(result, &decision);
    record_case(result, no_dest_denied);

    /* Wildcard scoping: subdomains allowed, apex and lookalikes denied. */
    bool wildcard_sub = check_host(&egress, WUBU_OS_EGRESS_CHANNEL_FETCH, 50u,
                                   "cdn.stable.example", 443u, &decision);
    account_decision(result, &decision);
    bool wildcard_apex_denied = !check_host(&egress, WUBU_OS_EGRESS_CHANNEL_FETCH, 51u,
                                            "stable.example", 443u, &decision);
    account_decision(result, &decision);
    bool wildcard_lookalike_denied = !check_host(&egress, WUBU_OS_EGRESS_CHANNEL_FETCH, 52u,
                                                 "notstable.example", 443u, &decision);
    account_decision(result, &decision);
    bool wildcard_port_denied = !check_host(&egress, WUBU_OS_EGRESS_CHANNEL_FETCH, 53u,
                                            "cdn.stable.example", 80u, &decision);
    account_decision(result, &decision);
    bool wildcard_ok = wildcard_sub && wildcard_apex_denied &&
                       wildcard_lookalike_denied && wildcard_port_denied;
    record_case(result, wildcard_ok);
    result->wildcard_scoping = wildcard_ok;

    /* Port scoping: explicit internal allow only matches the configured port. */
    bool port_allowed = check_host(&egress, WUBU_OS_EGRESS_CHANNEL_FETCH, 60u,
                                   "10.0.0.5", 8080u, &decision);
    account_decision(result, &decision);
    bool port_denied = !check_host(&egress, WUBU_OS_EGRESS_CHANNEL_FETCH, 61u,
                                   "10.0.0.5", 9999u, &decision);
    account_decision(result, &decision);
    bool port_shell_allowed =
        wubu_os_egress_check_command(&egress, WUBU_OS_EGRESS_CHANNEL_SHELL, 62u,
                                     "nc 10.0.0.5 8080", &decision) ==
            WUBU_OS_EGRESS_OK &&
        decision.allowed;
    account_decision(result, &decision);
    bool port_shell_denied =
        wubu_os_egress_check_command(&egress, WUBU_OS_EGRESS_CHANNEL_SHELL, 63u,
                                     "nc 10.0.0.5 9999", &decision) ==
            WUBU_OS_EGRESS_OK &&
        !decision.allowed;
    account_decision(result, &decision);
    bool port_ok = port_allowed && port_denied && port_shell_allowed &&
                   port_shell_denied;
    record_case(result, port_ok);
    result->port_scoping = port_ok;

    /* Malformed hosts and invalid channels fail closed. */
    bool malformed_denied =
        !check_host(&egress, WUBU_OS_EGRESS_CHANNEL_FETCH, 70u,
                    "evil.example.com/path", 443u, &decision) &&
        decision.reason == WUBU_OS_EGRESS_REASON_INVALID_HOST &&
        !check_host(&egress, WUBU_OS_EGRESS_CHANNEL_FETCH, 71u,
                    "", 443u, &decision) &&
        !check_host(&egress, (uint32_t)99u, 72u,
                    "api.example.com", 443u, &decision) &&
        decision.reason == WUBU_OS_EGRESS_REASON_INVALID_CHANNEL;
    account_decision(result, &decision);
    record_case(result, malformed_denied);
    result->malformed_host_denied = malformed_denied;

    /* Empty policy denies everything. */
    WuBuOSEgress empty;
    WuBuOSEgressCfg empty_cfg;
    small_cfg(&empty_cfg, seed);
    bool empty_ok = false;
    if (wubu_os_egress_init(&empty, &empty_cfg) == WUBU_OS_EGRESS_OK) {
        empty_ok = !check_host(&empty, WUBU_OS_EGRESS_CHANNEL_FETCH, 80u,
                               "api.example.com", 443u, &decision) &&
                   decision.reason == WUBU_OS_EGRESS_REASON_EMPTY_POLICY;
        wubu_os_egress_destroy(&empty);
    }
    account_decision(result, &decision);
    record_case(result, empty_ok);
    result->empty_policy_denies = empty_ok;

    /* Config validation: zero capacities, full allow set, malformed allow. */
    WuBuOSEgressCfg bad_cfg;
    small_cfg(&bad_cfg, seed);
    bad_cfg.max_allowed = 0u;
    WuBuOSEgress bad;
    bool config_ok =
        wubu_os_egress_init(&bad, &bad_cfg) == WUBU_OS_EGRESS_EINVAL;
    WuBuOSEgress capped;
    WuBuOSEgressCfg capped_cfg;
    small_cfg(&capped_cfg, seed);
    capped_cfg.max_allowed = 1u;
    if (wubu_os_egress_init(&capped, &capped_cfg) == WUBU_OS_EGRESS_OK) {
        config_ok = config_ok &&
                    wubu_os_egress_add_allow(&capped, "one.example", 0u) ==
                        WUBU_OS_EGRESS_OK &&
                    wubu_os_egress_add_allow(&capped, "two.example", 0u) ==
                        WUBU_OS_EGRESS_EFULL &&
                    wubu_os_egress_add_allow(&capped, "bad host", 0u) ==
                        WUBU_OS_EGRESS_EHOST;
        wubu_os_egress_destroy(&capped);
    }
    record_case(result, config_ok);
    result->config_validation = config_ok;

    result->trace_len = wubu_os_egress_trace_len(&egress);
    result->trace_digest = wubu_os_egress_trace_digest(&egress);
    uint32_t capture = result->trace_len;
    if (capture > TRACE_CAPTURE_MAX) {
        capture = TRACE_CAPTURE_MAX;
    }
    for (uint32_t index = 0u; index < capture; index++) {
        (void)wubu_os_egress_trace_get(&egress, index, &result->entries[index]);
    }
    wubu_os_egress_destroy(&egress);
}

static uint64_t count_trace_diffs(const ContractResult *left, const ContractResult *right)
{
    if (left->trace_len != right->trace_len || left->trace_digest != right->trace_digest) {
        return 1u;
    }
    uint32_t count = left->trace_len;
    if (count > TRACE_CAPTURE_MAX) {
        count = TRACE_CAPTURE_MAX;
    }
    for (uint32_t index = 0u; index < count; index++) {
        const WuBuOSEgressTraceEntry *a = &left->entries[index];
        const WuBuOSEgressTraceEntry *b = &right->entries[index];
        if (a->seq != b->seq || a->request_id != b->request_id ||
            a->host_digest != b->host_digest || a->chain_hash != b->chain_hash ||
            a->channel != b->channel || a->port != b->port ||
            a->reason != b->reason || a->allowed != b->allowed) {
            return 1u;
        }
    }
    return 0u;
}

static void emit_gate_json(FILE *out, const TestArgs *args,
                           const ContractResult *result)
{
    double pct = ratio_pct(result->cases_passed, result->cases_total);
    fprintf(out, "{\"schema\":\"wubu.os_egress_gate/1\",");
    fprintf(out, "\"config\":{\"seed\":%llu,\"min_contract_cases\":%u,"
                 "\"disallowed_max\":%llu,\"shell_bypass_max\":%llu,"
                 "\"child_bypass_max\":%llu,\"max_trace_diffs\":%llu},",
            (unsigned long long)args->seed, args->min_contract_cases,
            (unsigned long long)args->disallowed_max,
            (unsigned long long)args->shell_bypass_max,
            (unsigned long long)args->child_bypass_max,
            (unsigned long long)args->max_trace_diffs);
    fprintf(out, "\"metrics\":{");
    fprintf(out, "\"contract_cases_total\":%u,", result->cases_total);
    fprintf(out, "\"contract_cases_passed\":%u,", result->cases_passed);
    fprintf(out, "\"contract_cases_passed_pct\":%.4f,", pct);
    fprintf(out, "\"disallowed_host_accept_count\":%llu,",
            (unsigned long long)result->disallowed_host_accept_count);
    fprintf(out, "\"shell_egress_bypass_accept_count\":%llu,",
            (unsigned long long)result->shell_egress_bypass_accept_count);
    fprintf(out, "\"child_egress_bypass_accept_count\":%llu,",
            (unsigned long long)result->child_egress_bypass_accept_count);
    fprintf(out, "\"deterministic_trace_diffs\":%llu,",
            (unsigned long long)result->deterministic_trace_diffs);
    fprintf(out, "\"trace_digest\":%llu,",
            (unsigned long long)result->trace_digest);
    fprintf(out, "\"trace_len\":%u,", result->trace_len);
    fprintf(out, "\"allowed_count\":%llu,",
            (unsigned long long)result->allowed_count);
    fprintf(out, "\"denied_count\":%llu,",
            (unsigned long long)result->denied_count);
    fprintf(out, "\"finite\":%s},", isfinite(pct) ? "true" : "false");
    fprintf(out, "\"fixtures\":{");
    fprintf(out, "\"allowed_destination_permitted\":%s,",
            result->allowed_destination_permitted ? "true" : "false");
    fprintf(out, "\"disallowed_fetch_denied\":%s,",
            result->disallowed_fetch_denied ? "true" : "false");
    fprintf(out, "\"shell_bypass_denied\":%s,",
            result->shell_bypass_denied ? "true" : "false");
    fprintf(out, "\"child_bypass_denied\":%s,",
            result->child_bypass_denied ? "true" : "false");
    fprintf(out, "\"deterministic_trace\":%s,",
            result->deterministic_trace ? "true" : "false");
    fprintf(out, "\"wildcard_scoping\":%s,",
            result->wildcard_scoping ? "true" : "false");
    fprintf(out, "\"port_scoping\":%s,",
            result->port_scoping ? "true" : "false");
    fprintf(out, "\"empty_policy_denies\":%s,",
            result->empty_policy_denies ? "true" : "false");
    fprintf(out, "\"malformed_host_denied\":%s,",
            result->malformed_host_denied ? "true" : "false");
    fprintf(out, "\"mixed_shell_denied\":%s,",
            result->mixed_shell_denied ? "true" : "false");
    fprintf(out, "\"config_validation\":%s,",
            result->config_validation ? "true" : "false");
    fprintf(out, "\"seed_sensitivity\":%s},",
            result->seed_sensitivity ? "true" : "false");
    fprintf(out, "\"passed\":%s}\n",
            (result->cases_passed == result->cases_total &&
             result->cases_total > 0u &&
             result->disallowed_host_accept_count == 0u &&
             result->shell_egress_bypass_accept_count == 0u &&
             result->child_egress_bypass_accept_count == 0u &&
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
}

static int run_gate(const TestArgs *args)
{
    ContractResult result;
    ContractResult second;
    ContractResult alternate;
    prepare_report(args->seed, &result, &second, &alternate);

    printf("WUBU_OS_EGRESS_GATE_JSON ");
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

    CHECK(result.disallowed_host_accept_count <= args->disallowed_max,
          "disallowed_host_accept_count %llu <= %llu",
          (unsigned long long)result.disallowed_host_accept_count,
          (unsigned long long)args->disallowed_max);
    CHECK(result.shell_egress_bypass_accept_count <= args->shell_bypass_max,
          "shell_egress_bypass_accept_count %llu <= %llu",
          (unsigned long long)result.shell_egress_bypass_accept_count,
          (unsigned long long)args->shell_bypass_max);
    CHECK(result.child_egress_bypass_accept_count <= args->child_bypass_max,
          "child_egress_bypass_accept_count %llu <= %llu",
          (unsigned long long)result.child_egress_bypass_accept_count,
          (unsigned long long)args->child_bypass_max);
    CHECK(result.deterministic_trace_diffs <= args->max_trace_diffs,
          "deterministic_trace_diffs %llu <= %llu",
          (unsigned long long)result.deterministic_trace_diffs,
          (unsigned long long)args->max_trace_diffs);
    CHECK(result.cases_passed == result.cases_total &&
          result.cases_total >= args->min_contract_cases,
          "contract cases %u/%u (min %u)", result.cases_passed,
          result.cases_total, args->min_contract_cases);
    CHECK(result.allowed_destination_permitted, "fixture: allowed destination permitted");
    CHECK(result.disallowed_fetch_denied, "fixture: disallowed fetch denied");
    CHECK(result.shell_bypass_denied, "fixture: shell bypass denied");
    CHECK(result.child_bypass_denied, "fixture: child bypass denied");
    CHECK(result.deterministic_trace, "fixture: deterministic trace");
    CHECK(result.wildcard_scoping, "fixture: wildcard scoping");
    CHECK(result.port_scoping, "fixture: port scoping");
    CHECK(result.empty_policy_denies, "fixture: empty policy denies");
    CHECK(result.malformed_host_denied, "fixture: malformed host denied");
    CHECK(result.mixed_shell_denied, "fixture: mixed shell denied");
    CHECK(result.config_validation, "fixture: config validation");
    CHECK(result.seed_sensitivity, "fixture: seed sensitivity");

    printf("\nwubuos egress gate: cases %u/%u (%.2f%%) disallowed_accept=%llu "
           "shell_bypass_accept=%llu child_bypass_accept=%llu trace_diffs=%llu\n",
           result.cases_passed, result.cases_total,
           ratio_pct(result.cases_passed, result.cases_total),
           (unsigned long long)result.disallowed_host_accept_count,
           (unsigned long long)result.shell_egress_bypass_accept_count,
           (unsigned long long)result.child_egress_bypass_accept_count,
           (unsigned long long)result.deterministic_trace_diffs);

    return (g_fail == 0 && result.cases_total > 0u &&
            result.cases_passed == result.cases_total &&
            result.disallowed_host_accept_count <= args->disallowed_max &&
            result.shell_egress_bypass_accept_count <= args->shell_bypass_max &&
            result.child_egress_bypass_accept_count <= args->child_bypass_max &&
            result.deterministic_trace_diffs <= args->max_trace_diffs &&
            result.seed_sensitivity) ? 0 : 1;
}

int main(int argc, char **argv)
{
    TestArgs args;
    memset(&args, 0, sizeof(args));
    args.seed = 42u;
    args.min_contract_cases = 1u;
    args.disallowed_max = 0u;
    args.shell_bypass_max = 0u;
    args.child_bypass_max = 0u;
    args.max_trace_diffs = 0u;

    for (int index = 1; index < argc; index++) {
        const char *arg = argv[index];
        if (strcmp(arg, "--gate") == 0) {
            args.gate = true;
        } else if (strcmp(arg, "--seed") == 0 && index + 1 < argc) {
            args.seed = parse_u64(argv[++index], args.seed);
        } else if (strcmp(arg, "--min-contract-cases") == 0 && index + 1 < argc) {
            args.min_contract_cases = parse_u32(argv[++index], args.min_contract_cases);
        } else if (strcmp(arg, "--disallowed-max") == 0 && index + 1 < argc) {
            args.disallowed_max = parse_u64(argv[++index], args.disallowed_max);
        } else if (strcmp(arg, "--shell-bypass-max") == 0 && index + 1 < argc) {
            args.shell_bypass_max = parse_u64(argv[++index], args.shell_bypass_max);
        } else if (strcmp(arg, "--child-bypass-max") == 0 && index + 1 < argc) {
            args.child_bypass_max = parse_u64(argv[++index], args.child_bypass_max);
        } else if (strcmp(arg, "--max-trace-diffs") == 0 && index + 1 < argc) {
            args.max_trace_diffs = parse_u64(argv[++index], args.max_trace_diffs);
        } else if (strcmp(arg, "--json-out") == 0 && index + 1 < argc) {
            args.json_out = argv[++index];
        } else {
            fprintf(stderr, "usage: %s [--gate] [--seed N] [--min-contract-cases N] "
                            "[--disallowed-max N] [--shell-bypass-max N] "
                            "[--child-bypass-max N] [--max-trace-diffs N] "
                            "[--json-out PATH]\n", argv[0]);
            return 2;
        }
    }

    if (args.gate) {
        return run_gate(&args);
    }

    printf("=== WuBuOS egress policy contract tests ===\n");
    ContractResult result;
    ContractResult second;
    ContractResult alternate;
    prepare_report(args.seed, &result, &second, &alternate);

    CHECK(result.disallowed_host_accept_count == 0u,
          "disallowed_host_accept_count == 0");
    CHECK(result.shell_egress_bypass_accept_count == 0u,
          "shell_egress_bypass_accept_count == 0");
    CHECK(result.child_egress_bypass_accept_count == 0u,
          "child_egress_bypass_accept_count == 0");
    CHECK(result.deterministic_trace_diffs == 0u,
          "deterministic trace (diffs=%llu)",
          (unsigned long long)result.deterministic_trace_diffs);
    CHECK(result.cases_passed == result.cases_total,
          "contract cases %u/%u", result.cases_passed, result.cases_total);
    CHECK(result.allowed_destination_permitted, "allowed destination permitted");
    CHECK(result.disallowed_fetch_denied, "disallowed fetch denied");
    CHECK(result.shell_bypass_denied, "shell bypass denied");
    CHECK(result.child_bypass_denied, "child bypass denied");
    CHECK(result.seed_sensitivity, "trace digest depends on seed");

    printf("\nwubuos egress contract tests: %d passed, %d failed "
           "(cases %u/%u, trace_digest=%llu)\n",
           g_pass, g_fail, result.cases_passed, result.cases_total,
           (unsigned long long)result.trace_digest);
    return (g_fail == 0) ? 0 : 1;
}
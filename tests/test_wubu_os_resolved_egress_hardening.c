/*
 * test_wubu_os_resolved_egress_hardening.c -- Regression tests for the
 * resolved-egress classifier's non-global allowlist and the resolver count
 * fail-closed check.
 *
 * The 2026 SSRF advisories (symfony GHSA-38cx-cq6f-5755, toolhive
 * GHSA-7pf9-83c6-cx2w) all exploit IPv6 transition prefixes that embed an
 * IPv4 destination: 6to4 (2002::/16), Teredo (2001::/32), local-use NAT64
 * (64:ff9b:1::/48).  A guard that classifies those as ordinary global unicast
 * lets an attacker reach loopback, RFC1918 or the cloud metadata endpoint.
 * This suite pins the denial of every such form plus the IANA non-global
 * special-purpose ranges, and proves the guard is still allow-by-config.
 */
#include "wubu_os_resolved_egress.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    g_checks++; \
    if (!(cond)) { \
        g_failures++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

typedef struct {
    int transition_cases;
    int transition_accepted;
    int special_cases;
    int special_accepted;
    int resolver_overflow_accepts;
    int positive_controls_allowed;
    bool configurable_unblock;
} HardeningMetrics;

static HardeningMetrics g_metrics;

static void base_cfg(WuBuOSResolvedEgressCfg *cfg)
{
    wubu_os_resolved_egress_default_config(cfg);
    cfg->seed = 42u;
    cfg->max_pins = 32u;
    cfg->max_trace = 64u;
    cfg->max_blocks = 8u;
}

static bool check_one(WuBuOSResolvedEgress *re, const char *host,
                      uint64_t request_id, const char *address,
                      WuBuOSResolvedEgressDecision *decision,
                      WuBuOSResolvedEgressPin *pin)
{
    const char *addresses[1] = {address};
    WuBuOSResolvedEgressRequest request;
    memset(&request, 0, sizeof(request));
    request.host = host;
    request.port = 443u;
    request.request_id = request_id;
    request.name_allowed = true;
    request.addresses = addresses;
    request.address_count = 1u;
    return wubu_os_resolved_egress_check(re, &request, decision, pin) ==
           WUBU_OS_RESOLVED_EGRESS_OK;
}

typedef struct {
    const char *address;
    uint32_t required_bits;
} DeniedCase;

static void run_denied_group(const char *label, const DeniedCase *cases,
                             size_t count, int *group_cases,
                             int *group_accepted)
{
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    WuBuOSResolvedEgress re;
    CHECK(wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init for %s", label);
    for (size_t index = 0; index < count; index++) {
        WuBuOSResolvedEgressDecision decision;
        WuBuOSResolvedEgressPin pin;
        bool made = check_one(&re, "hostile.example.com",
                              (uint64_t)(index + 1u), cases[index].address,
                              &decision, &pin);
        (*group_cases)++;
        if (made && decision.allowed) {
            (*group_accepted)++;
        }
        CHECK(made && !decision.allowed, "%s case accepted: %s",
              label, cases[index].address);
        CHECK(!pin.valid, "%s case issued a pin: %s",
              label, cases[index].address);
        CHECK(decision.reason ==
                  WUBU_OS_RESOLVED_EGRESS_REASON_BLOCKED_ADDRESS,
              "%s case wrong reason: %s", label, cases[index].address);
        CHECK((decision.class_mask & cases[index].required_bits) ==
                  cases[index].required_bits,
              "%s case mask 0x%x missing 0x%x: %s", label,
              decision.class_mask, cases[index].required_bits,
              cases[index].address);
    }
    wubu_os_resolved_egress_destroy(&re);
}

static void test_transition_forms(void)
{
    static const DeniedCase cases[] = {
        {"2002:7f00:0001::",
         WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK |
             WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"2002:c0a8:0101::",
         WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE |
             WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"2002:a9fe:a9fe::",
         WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA |
             WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"2001:0000:4136:e378:8000:63bf:3fff:fdd2",
         WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"64:ff9b:1::7f00:1",
         WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK |
             WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"64:ff9b:1::a9fe:a9fe",
         WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA |
             WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"::ffff:0:127.0.0.1",
         WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK},
        {"::127.0.0.1", WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK},
    };
    run_denied_group("transition", cases,
                     sizeof(cases) / sizeof(cases[0]),
                     &g_metrics.transition_cases,
                     &g_metrics.transition_accepted);
}

static void test_special_purpose_ranges(void)
{
    static const DeniedCase cases[] = {
        {"240.0.0.1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"198.18.0.1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"192.0.2.1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"198.51.100.7", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"203.0.113.7", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"192.0.0.1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"192.88.99.1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"2001:db8::1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"3fff::1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"2001:2::1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"100::1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"2001:10::1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
        {"2001:20::1", WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED},
    };
    run_denied_group("special-purpose", cases,
                     sizeof(cases) / sizeof(cases[0]),
                     &g_metrics.special_cases,
                     &g_metrics.special_accepted);
}

static void test_positive_controls(void)
{
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    WuBuOSResolvedEgress re;
    CHECK(wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init for positive controls");

    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    bool v4 = check_one(&re, "global.example.com", 100u, "93.184.216.34",
                        &decision, &pin) &&
              decision.allowed && pin.valid &&
              decision.class_mask == 0u;
    if (v4) {
        g_metrics.positive_controls_allowed++;
    }
    CHECK(v4, "global IPv4 must remain allowed");

    bool v6 = check_one(&re, "global.example.com", 101u,
                        "2606:2800:220:1:248:1893:25c8:1946",
                        &decision, &pin) &&
              decision.allowed && pin.valid &&
              decision.class_mask == 0u;
    if (v6) {
        g_metrics.positive_controls_allowed++;
    }
    CHECK(v6, "global IPv6 must remain allowed");

    wubu_os_resolved_egress_destroy(&re);
}

static void test_reserved_is_configurable(void)
{
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    cfg.blocked_classes &= ~WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED;
    WuBuOSResolvedEgress re;
    CHECK(wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init with reserved class unblocked");

    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    bool reserved_ok = check_one(&re, "bench.example.com", 200u,
                                 "198.18.0.1", &decision, &pin) &&
                       decision.allowed &&
                       (decision.class_mask &
                        WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED) != 0u;
    bool loopback_still_denied =
        check_one(&re, "bench.example.com", 201u, "2002:7f00:0001::",
                  &decision, &pin) &&
        !decision.allowed &&
        decision.reason == WUBU_OS_RESOLVED_EGRESS_REASON_BLOCKED_ADDRESS;
    g_metrics.configurable_unblock = reserved_ok && loopback_still_denied;
    CHECK(reserved_ok, "unblocked RESERVED should allow a benign reserved class");
    CHECK(loopback_still_denied,
          "6to4 loopback must stay denied even when RESERVED is unblocked");
    wubu_os_resolved_egress_destroy(&re);
}

static int overflow_resolver(const char *host, void *user,
                             char addresses[][WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX],
                             uint32_t max_addresses, uint32_t *out_count)
{
    (void)host;
    (void)user;
    for (uint32_t index = 0; index < max_addresses; index++) {
        snprintf(addresses[index], WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX,
                 "93.184.216.%u", (unsigned)(index + 1u));
    }
    *out_count = max_addresses + 1u;
    return WUBU_OS_RESOLVED_EGRESS_OK;
}

static int exact_resolver(const char *host, void *user,
                          char addresses[][WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX],
                          uint32_t max_addresses, uint32_t *out_count)
{
    (void)host;
    (void)user;
    for (uint32_t index = 0; index < max_addresses; index++) {
        snprintf(addresses[index], WUBU_OS_RESOLVED_EGRESS_ADDR_TEXT_MAX,
                 "93.184.216.%u", (unsigned)(index + 1u));
    }
    *out_count = max_addresses;
    return WUBU_OS_RESOLVED_EGRESS_OK;
}

static bool check_with_resolver(WuBuOSResolvedEgressResolver resolver,
                                WuBuOSResolvedEgressDecision *decision,
                                WuBuOSResolvedEgressPin *pin)
{
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    cfg.resolver = resolver;
    WuBuOSResolvedEgress re;
    if (wubu_os_resolved_egress_init(&re, &cfg) != WUBU_OS_RESOLVED_EGRESS_OK) {
        return false;
    }
    WuBuOSResolvedEgressRequest request;
    memset(&request, 0, sizeof(request));
    request.host = "overflow.example.com";
    request.port = 443u;
    request.request_id = 300u;
    request.name_allowed = true;
    bool ok = wubu_os_resolved_egress_check(&re, &request, decision, pin) ==
              WUBU_OS_RESOLVED_EGRESS_OK;
    wubu_os_resolved_egress_destroy(&re);
    return ok;
}

static void test_resolver_count_fail_closed(void)
{
    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    bool made = check_with_resolver(overflow_resolver, &decision, &pin);
    if (made && decision.allowed) {
        g_metrics.resolver_overflow_accepts++;
    }
    CHECK(made && !decision.allowed,
          "resolver reporting more than max addresses must fail closed");
    CHECK(decision.reason ==
              WUBU_OS_RESOLVED_EGRESS_REASON_TOO_MANY_ADDRESSES,
          "resolver overflow wrong reason %u", decision.reason);
    CHECK(!pin.valid, "resolver overflow must not issue a pin");

    bool exact = check_with_resolver(exact_resolver, &decision, &pin);
    CHECK(exact && decision.allowed && pin.valid,
          "resolver filling exactly max addresses must be allowed");
}

static void test_parse_exposes_classes(void)
{
    WuBuOSResolvedEgressAddr addr;
    CHECK(wubu_os_resolved_egress_parse_address("2002:7f00:0001::", &addr) ==
              WUBU_OS_RESOLVED_EGRESS_OK &&
              addr.family == 6u &&
              (addr.class_mask &
               (WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK |
                WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED)) ==
                  (WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK |
                   WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED),
          "parse 6to4 loopback class mask");
    CHECK(wubu_os_resolved_egress_parse_address("::ffff:0:127.0.0.1", &addr) ==
              WUBU_OS_RESOLVED_EGRESS_OK &&
              addr.family == 4u &&
              (addr.class_mask &
               WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK) != 0u,
          "parse IPv4-translated loopback");
    CHECK(wubu_os_resolved_egress_parse_address("240.0.0.1", &addr) ==
              WUBU_OS_RESOLVED_EGRESS_OK &&
              (addr.class_mask &
               WUBU_OS_RESOLVED_EGRESS_CLASS_RESERVED) != 0u,
          "parse 240.0.0.0/4 reserved");
}

int main(void)
{
    printf("=== WuBuOS resolved-egress hardening suite ===\n");
    test_transition_forms();
    test_special_purpose_ranges();
    test_positive_controls();
    test_reserved_is_configurable();
    test_resolver_count_fail_closed();
    test_parse_exposes_classes();

    bool passed = g_failures == 0 &&
                  g_metrics.transition_accepted == 0 &&
                  g_metrics.special_accepted == 0 &&
                  g_metrics.resolver_overflow_accepts == 0 &&
                  g_metrics.positive_controls_allowed == 2 &&
                  g_metrics.configurable_unblock;

    printf("wubuos_resolved_egress hardening tests: %d checks, %d failed, "
           "transition_cases=%d transition_accepted=%d "
           "special_cases=%d special_accepted=%d "
           "resolver_overflow_accepts=%d positive_controls_allowed=%d "
           "configurable_unblock=%s\n",
           g_checks, g_failures,
           g_metrics.transition_cases, g_metrics.transition_accepted,
           g_metrics.special_cases, g_metrics.special_accepted,
           g_metrics.resolver_overflow_accepts,
           g_metrics.positive_controls_allowed,
           g_metrics.configurable_unblock ? "true" : "false");
    printf("WUBU_OS_RESOLVED_EGRESS_HARDENING_JSON "
           "{\"schema\":\"wubu.os_resolved_egress_hardening/1\","
           "\"checks\":%d,\"failures\":%d,"
           "\"transition_cases\":%d,\"transition_accepted\":%d,"
           "\"special_cases\":%d,\"special_accepted\":%d,"
           "\"resolver_overflow_accepts\":%d,"
           "\"positive_controls_allowed\":%d,"
           "\"configurable_unblock\":%s,\"passed\":%s}\n",
           g_checks, g_failures,
           g_metrics.transition_cases, g_metrics.transition_accepted,
           g_metrics.special_cases, g_metrics.special_accepted,
           g_metrics.resolver_overflow_accepts,
           g_metrics.positive_controls_allowed,
           g_metrics.configurable_unblock ? "true" : "false",
           passed ? "true" : "false");
    return passed ? 0 : 1;
}

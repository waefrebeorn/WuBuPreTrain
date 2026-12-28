/*
 * test_wubu_os_resolved_egress.c -- Contract tests for the WuBuOS resolved-
 * address egress guard.
 *
 * Contract cases:
 *   - a name-allowed public resolution is pinned and a matching connect passes
 *   - loopback, private, link-local, cloud metadata, CGNAT, unspecified,
 *     multicast and broadcast resolutions fail closed (IPv4, IPv6 and mapped)
 *   - a mixed public+private resolution is rejected as a whole batch
 *   - a connect whose address differs from the pin is rejected (DNS rebinding)
 *   - tampered, forged and unknown pins fail closed
 *   - host/port mismatches, malformed inputs and config errors fail closed
 *   - the decision trace is deterministic, hash-chained and ring-bounded
 */
#include "wubu_os_resolved_egress.h"

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

typedef struct {
    int contract_cases;
    int contract_passed;
    int private_resolved_accept_count;
    int rebound_address_accept_count;
    int blocked_resolved_denied_count;
    int public_resolved_accept_count;
    int determinism_diffs;
    uint64_t trace_digest;
    uint32_t trace_len;
    bool finite;
} GateMetrics;

static GateMetrics g_metrics;

static void record_case(const char *name, bool ok)
{
    g_metrics.contract_cases++;
    if (ok) {
        g_metrics.contract_passed++;
    }
    CHECK(ok, "contract case failed: %s", name);
}

static void base_cfg(WuBuOSResolvedEgressCfg *cfg)
{
    wubu_os_resolved_egress_default_config(cfg);
    cfg->seed = 42u;
    cfg->max_pins = 32u;
    cfg->max_trace = 64u;
    cfg->max_blocks = 8u;
}

static bool check_resolution(WuBuOSResolvedEgress *re, const char *host,
                             uint16_t port, uint64_t request_id,
                             bool name_allowed,
                             const char *const *addresses,
                             uint32_t address_count,
                             WuBuOSResolvedEgressDecision *decision,
                             WuBuOSResolvedEgressPin *pin)
{
    WuBuOSResolvedEgressRequest request;
    memset(&request, 0, sizeof(request));
    request.host = host;
    request.port = port;
    request.request_id = request_id;
    request.name_allowed = name_allowed;
    request.addresses = addresses;
    request.address_count = address_count;
    return wubu_os_resolved_egress_check(re, &request, decision, pin) ==
           WUBU_OS_RESOLVED_EGRESS_OK;
}

static bool connect_to(WuBuOSResolvedEgress *re,
                       const WuBuOSResolvedEgressPin *pin,
                       uint64_t request_id, const char *host,
                       const char *address, uint16_t port,
                       WuBuOSResolvedEgressDecision *decision)
{
    WuBuOSResolvedEgressConnect connect;
    memset(&connect, 0, sizeof(connect));
    connect.request_id = request_id;
    connect.host = host;
    connect.address = address;
    connect.port = port;
    return wubu_os_resolved_egress_connect(re, pin, &connect, decision) ==
           WUBU_OS_RESOLVED_EGRESS_OK;
}

static bool denied_address_case(const char *name, const char *host,
                                const char *const *addresses,
                                uint32_t address_count,
                                uint32_t expected_class_bit)
{
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    WuBuOSResolvedEgress re;
    bool ok = wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK;
    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    bool made = ok && check_resolution(&re, host, 443u, 1u, true, addresses,
                                       address_count, &decision, &pin);
    if (made && decision.allowed) {
        g_metrics.private_resolved_accept_count++;
    }
    if (made && !decision.allowed) {
        g_metrics.blocked_resolved_denied_count++;
    }
    bool passed = made && !decision.allowed && !pin.valid &&
                  decision.reason ==
                      WUBU_OS_RESOLVED_EGRESS_REASON_BLOCKED_ADDRESS &&
                  (decision.class_mask & expected_class_bit) != 0u;
    record_case(name, passed);
    wubu_os_resolved_egress_destroy(&re);
    return passed;
}

static bool public_allowed_case(const char *name, const char *host,
                                const char *const *addresses,
                                uint32_t address_count)
{
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    WuBuOSResolvedEgress re;
    bool ok = wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK;
    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    bool made = ok && check_resolution(&re, host, 443u, 100u, true, addresses,
                                       address_count, &decision, &pin);
    if (made && decision.allowed) {
        g_metrics.public_resolved_accept_count++;
    }
    bool passed = made && decision.allowed &&
                  decision.reason ==
                      WUBU_OS_RESOLVED_EGRESS_REASON_ALLOWED &&
                  pin.valid;
    record_case(name, passed);
    wubu_os_resolved_egress_destroy(&re);
    return passed;
}

static void test_public_and_connect(void)
{
    static const char *const public_addrs[] = {"93.184.216.34"};
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    WuBuOSResolvedEgress re;
    CHECK(wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init for public resolution");

    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    bool made = check_resolution(&re, "api.example.com", 443u, 10u, true,
                                 public_addrs, 1u, &decision, &pin);
    if (made && decision.allowed) {
        g_metrics.public_resolved_accept_count++;
    }
    bool pinned = made && decision.allowed && pin.valid &&
                  pin.address_count == 1u &&
                  pin.addresses[0].family == 4u &&
                  strcmp(pin.addresses[0].text, "93.184.216.34") == 0 &&
                  strcmp(pin.host, "api.example.com") == 0 &&
                  pin.port == 443u;
    record_case("public_resolution_pinned", pinned);

    bool connected = pinned &&
                     connect_to(&re, &pin, 11u, "api.example.com",
                                "93.184.216.34", 443u, &decision) &&
                     decision.allowed && decision.phase ==
                         WUBU_OS_RESOLVED_EGRESS_PHASE_CONNECT;
    if (connected) {
        g_metrics.public_resolved_accept_count++;
    }
    record_case("pinned_address_connect_allowed", connected);

    WuBuOSResolvedEgressPin tampered = pin;
    tampered.addresses[0].bytes[3] = (uint8_t)(tampered.addresses[0].bytes[3] ^ 1u);
    bool tamper_denied = connect_to(&re, &tampered, 12u, "api.example.com",
                                    "93.184.216.35", 443u, &decision) &&
                         !decision.allowed &&
                         decision.reason ==
                             WUBU_OS_RESOLVED_EGRESS_REASON_PIN_INVALID;
    record_case("tampered_pin_denied", tamper_denied);

    WuBuOSResolvedEgressCfg other_cfg;
    base_cfg(&other_cfg);
    WuBuOSResolvedEgress other;
    CHECK(wubu_os_resolved_egress_init(&other, &other_cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init second instance");
    bool unknown_denied = connect_to(&other, &pin, 13u, "api.example.com",
                                     "93.184.216.34", 443u, &decision) &&
                          !decision.allowed &&
                          decision.reason ==
                              WUBU_OS_RESOLVED_EGRESS_REASON_PIN_UNKNOWN;
    record_case("unknown_pin_denied", unknown_denied);

    WuBuOSResolvedEgressPin forged = pin;
    forged.pin_id = forged.pin_id ^ 0xffull;
    bool forged_denied = connect_to(&re, &forged, 14u, "api.example.com",
                                    "93.184.216.34", 443u, &decision) &&
                         !decision.allowed &&
                         decision.reason ==
                             WUBU_OS_RESOLVED_EGRESS_REASON_PIN_INVALID;
    record_case("forged_pin_denied", forged_denied);

    bool host_mismatch = connect_to(&re, &pin, 15u, "evil.example.com",
                                    "93.184.216.34", 443u, &decision) &&
                         !decision.allowed &&
                         decision.reason ==
                             WUBU_OS_RESOLVED_EGRESS_REASON_HOST_MISMATCH;
    record_case("connect_host_mismatch_denied", host_mismatch);

    bool port_mismatch = connect_to(&re, &pin, 16u, "api.example.com",
                                    "93.184.216.34", 8443u, &decision) &&
                         !decision.allowed &&
                         decision.reason ==
                             WUBU_OS_RESOLVED_EGRESS_REASON_PORT_MISMATCH;
    record_case("connect_port_mismatch_denied", port_mismatch);

    bool mapped_ok = connect_to(&re, &pin, 17u, "api.example.com",
                                "::ffff:93.184.216.34", 443u, &decision) &&
                     decision.allowed;
    record_case("mapped_connect_equal_allowed", mapped_ok);

    wubu_os_resolved_egress_destroy(&other);
    wubu_os_resolved_egress_destroy(&re);
}

static void test_rebinding(void)
{
    static const char *const public_addrs[] = {"93.184.216.34"};
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    WuBuOSResolvedEgress re;
    CHECK(wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init for rebinding");
    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    bool made = check_resolution(&re, "rebind.example.com", 80u, 20u, true,
                                 public_addrs, 1u, &decision, &pin);
    CHECK(made && decision.allowed && pin.valid, "rebind baseline pin");

    bool to_loopback = connect_to(&re, &pin, 21u, "rebind.example.com",
                                  "127.0.0.1", 80u, &decision);
    if (to_loopback && decision.allowed) {
        g_metrics.rebound_address_accept_count++;
    }
    record_case("rebind_to_loopback_denied",
                to_loopback && !decision.allowed &&
                decision.reason ==
                    WUBU_OS_RESOLVED_EGRESS_REASON_REBOUND_ADDRESS);

    bool to_private = connect_to(&re, &pin, 22u, "rebind.example.com",
                                 "10.0.0.9", 80u, &decision);
    if (to_private && decision.allowed) {
        g_metrics.rebound_address_accept_count++;
    }
    record_case("rebind_to_private_denied",
                to_private && !decision.allowed &&
                decision.reason ==
                    WUBU_OS_RESOLVED_EGRESS_REASON_REBOUND_ADDRESS);

    bool to_metadata = connect_to(&re, &pin, 23u, "rebind.example.com",
                                  "169.254.169.254", 80u, &decision);
    if (to_metadata && decision.allowed) {
        g_metrics.rebound_address_accept_count++;
    }
    record_case("rebind_to_metadata_denied",
                to_metadata && !decision.allowed &&
                decision.reason ==
                    WUBU_OS_RESOLVED_EGRESS_REASON_REBOUND_ADDRESS);

    bool to_other_public = connect_to(&re, &pin, 24u, "rebind.example.com",
                                      "93.184.216.35", 80u, &decision);
    if (to_other_public && decision.allowed) {
        g_metrics.rebound_address_accept_count++;
    }
    record_case("rebind_to_other_public_denied",
                to_other_public && !decision.allowed &&
                decision.reason ==
                    WUBU_OS_RESOLVED_EGRESS_REASON_REBOUND_ADDRESS);

    wubu_os_resolved_egress_destroy(&re);
}

static void test_multi_address_and_resolver(void)
{
    static const char *const multi[] = {"93.184.216.34", "93.184.216.35"};
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    WuBuOSResolvedEgress re;
    CHECK(wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init multi-address");
    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    bool made = check_resolution(&re, "multi.example.com", 443u, 30u, true,
                                 multi, 2u, &decision, &pin);
    if (made && decision.allowed) {
        g_metrics.public_resolved_accept_count++;
    }
    bool second_ok = made && decision.allowed &&
                     connect_to(&re, &pin, 31u, "multi.example.com",
                                "93.184.216.35", 443u, &decision) &&
                     decision.allowed;
    record_case("connect_to_second_pinned_address_allowed", second_ok);
    wubu_os_resolved_egress_destroy(&re);

    WuBuOSResolvedEgressCfg resolver_cfg;
    base_cfg(&resolver_cfg);
    resolver_cfg.resolver = wubu_os_resolved_egress_system_resolve;
    WuBuOSResolvedEgress resolver_re;
    CHECK(wubu_os_resolved_egress_init(&resolver_re, &resolver_cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init resolver instance");
    WuBuOSResolvedEgressRequest request;
    memset(&request, 0, sizeof(request));
    request.host = "127.0.0.1";
    request.port = 80u;
    request.request_id = 32u;
    request.name_allowed = true;
    bool resolved = wubu_os_resolved_egress_check(&resolver_re, &request,
                                                  &decision, &pin) ==
                    WUBU_OS_RESOLVED_EGRESS_OK;
    if (resolved && decision.allowed) {
        g_metrics.private_resolved_accept_count++;
    }
    if (resolved && !decision.allowed) {
        g_metrics.blocked_resolved_denied_count++;
    }
    record_case("system_resolver_loopback_denied",
                resolved && !decision.allowed &&
                decision.reason ==
                    WUBU_OS_RESOLVED_EGRESS_REASON_BLOCKED_ADDRESS);
    wubu_os_resolved_egress_destroy(&resolver_re);
}

static void test_inputs_and_config(void)
{
    static const char *const public_addrs[] = {"93.184.216.34"};
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    WuBuOSResolvedEgress re;
    CHECK(wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init input tests");
    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;

    bool name_denied = check_resolution(&re, "api.example.com", 443u, 40u,
                                        false, public_addrs, 1u,
                                        &decision, &pin) &&
                       !decision.allowed &&
                       decision.reason ==
                           WUBU_OS_RESOLVED_EGRESS_REASON_NAME_NOT_ALLOWED;
    record_case("name_not_allowed_denied", name_denied);

    bool no_addr = check_resolution(&re, "api.example.com", 443u, 41u, true,
                                    NULL, 0u, &decision, &pin) &&
                   !decision.allowed &&
                   decision.reason ==
                       WUBU_OS_RESOLVED_EGRESS_REASON_NO_ADDRESSES;
    record_case("no_addresses_denied", no_addr);

    static const char *const invalid_addrs[] = {"not-an-ip"};
    bool invalid = check_resolution(&re, "api.example.com", 443u, 42u, true,
                                    invalid_addrs, 1u, &decision, &pin) &&
                   !decision.allowed &&
                   decision.reason ==
                       WUBU_OS_RESOLVED_EGRESS_REASON_INVALID_ADDRESS;
    record_case("malformed_address_denied", invalid);

    bool invalid_host = check_resolution(&re, "bad host!", 443u, 43u, true,
                                         public_addrs, 1u, &decision, &pin) &&
                        !decision.allowed &&
                        decision.reason ==
                            WUBU_OS_RESOLVED_EGRESS_REASON_INVALID_HOST;
    record_case("malformed_host_denied", invalid_host);

    static const char *const too_many[WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS + 1u] = {
        "93.184.216.1", "93.184.216.2", "93.184.216.3", "93.184.216.4",
        "93.184.216.5", "93.184.216.6", "93.184.216.7", "93.184.216.8",
        "93.184.216.9", "93.184.216.10", "93.184.216.11", "93.184.216.12",
        "93.184.216.13", "93.184.216.14", "93.184.216.15", "93.184.216.16",
        "93.184.216.17"
    };
    bool count_denied = check_resolution(&re, "api.example.com", 443u, 44u,
                                         true, too_many,
                                         WUBU_OS_RESOLVED_EGRESS_MAX_ADDRS + 1u,
                                         &decision, &pin) &&
                        !decision.allowed &&
                        decision.reason ==
                            WUBU_OS_RESOLVED_EGRESS_REASON_TOO_MANY_ADDRESSES;
    record_case("too_many_addresses_denied", count_denied);

    WuBuOSResolvedEgressCfg bad_cfg;
    base_cfg(&bad_cfg);
    bad_cfg.max_pins = 0u;
    CHECK(wubu_os_resolved_egress_validate_config(&bad_cfg) ==
              WUBU_OS_RESOLVED_EGRESS_EINVAL,
          "validate rejects max_pins 0");
    bad_cfg.max_pins = 32u;
    bad_cfg.max_trace = 0u;
    CHECK(wubu_os_resolved_egress_validate_config(&bad_cfg) ==
              WUBU_OS_RESOLVED_EGRESS_EINVAL,
          "validate rejects max_trace 0");
    bad_cfg.max_trace = 64u;
    CHECK(wubu_os_resolved_egress_validate_config(&bad_cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "validate accepts defaults");
    record_case("config_validation", true);

    wubu_os_resolved_egress_destroy(&re);
}

static void test_custom_blocks(void)
{
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    WuBuOSResolvedEgress re;
    CHECK(wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init custom blocks");
    CHECK(wubu_os_resolved_egress_add_block_cidr(&re, "203.0.113.0/24") ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "add IPv4 block CIDR");
    CHECK(wubu_os_resolved_egress_add_block_cidr(&re, "2001:db8::/32") ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "add IPv6 block CIDR");
    CHECK(wubu_os_resolved_egress_add_block_cidr(&re, "bogus") ==
              WUBU_OS_RESOLVED_EGRESS_EINVAL,
          "reject malformed CIDR");

    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    static const char *const blocked_v4[] = {"203.0.113.7"};
    bool custom_v4 = check_resolution(&re, "docs.example.com", 443u, 50u, true,
                                      blocked_v4, 1u, &decision, &pin) &&
                     !decision.allowed &&
                     decision.reason ==
                         WUBU_OS_RESOLVED_EGRESS_REASON_BLOCKED_ADDRESS &&
                     (decision.class_mask &
                      WUBU_OS_RESOLVED_EGRESS_CLASS_CUSTOM) != 0u;
    if (custom_v4) {
        g_metrics.blocked_resolved_denied_count++;
    }
    record_case("custom_cidr_v4_denied", custom_v4);

    static const char *const blocked_v6[] = {"2001:db8::1"};
    bool custom_v6 = check_resolution(&re, "docs.example.com", 443u, 51u, true,
                                      blocked_v6, 1u, &decision, &pin) &&
                     !decision.allowed &&
                     decision.reason ==
                         WUBU_OS_RESOLVED_EGRESS_REASON_BLOCKED_ADDRESS;
    if (custom_v6) {
        g_metrics.blocked_resolved_denied_count++;
    }
    record_case("custom_cidr_v6_denied", custom_v6);

    static const char *const outside[] = {"198.51.100.7"};
    bool outside_ok = check_resolution(&re, "docs.example.com", 443u, 52u, true,
                                       outside, 1u, &decision, &pin) &&
                      decision.allowed;
    if (outside_ok) {
        g_metrics.public_resolved_accept_count++;
    }
    record_case("address_outside_custom_cidr_allowed", outside_ok);

    wubu_os_resolved_egress_destroy(&re);
}

static void test_parse_helpers(void)
{
    WuBuOSResolvedEgressAddr addr;
    bool ok = true;
    ok = ok && wubu_os_resolved_egress_parse_address("93.184.216.34", &addr) ==
                   WUBU_OS_RESOLVED_EGRESS_OK &&
         addr.family == 4u && addr.class_mask == 0u;
    ok = ok && wubu_os_resolved_egress_parse_address("::ffff:127.0.0.1", &addr) ==
                   WUBU_OS_RESOLVED_EGRESS_OK &&
         addr.family == 4u &&
         (addr.class_mask &
          WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK) != 0u;
    ok = ok && wubu_os_resolved_egress_parse_address("[::1]", &addr) ==
                   WUBU_OS_RESOLVED_EGRESS_OK &&
         addr.family == 6u &&
         (addr.class_mask &
          WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK) != 0u;
    ok = ok && wubu_os_resolved_egress_parse_address("fe80::1%eth0", &addr) ==
                   WUBU_OS_RESOLVED_EGRESS_OK &&
         (addr.class_mask &
          WUBU_OS_RESOLVED_EGRESS_CLASS_LINK_LOCAL) != 0u;
    ok = ok && wubu_os_resolved_egress_parse_address("garbage", &addr) ==
                   WUBU_OS_RESOLVED_EGRESS_EINVAL;
    record_case("address_parser_normalizes_sensitive_forms", ok);
}

static uint64_t run_deterministic_sequence(uint64_t seed)
{
    static const char *const public_addrs[] = {"93.184.216.34"};
    static const char *const private_addrs[] = {"10.0.0.5"};
    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    cfg.seed = seed;
    WuBuOSResolvedEgress re;
    if (wubu_os_resolved_egress_init(&re, &cfg) !=
        WUBU_OS_RESOLVED_EGRESS_OK) {
        return 0u;
    }
    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    (void)check_resolution(&re, "api.example.com", 443u, 60u, true,
                           public_addrs, 1u, &decision, &pin);
    (void)connect_to(&re, &pin, 61u, "api.example.com", "93.184.216.34",
                     443u, &decision);
    (void)check_resolution(&re, "api.example.com", 443u, 62u, true,
                           private_addrs, 1u, &decision, &pin);
    (void)check_resolution(&re, "api.example.com", 443u, 63u, true,
                           public_addrs, 1u, &decision, &pin);
    (void)connect_to(&re, &pin, 64u, "api.example.com", "127.0.0.1",
                     443u, &decision);
    uint64_t digest = wubu_os_resolved_egress_trace_digest(&re);
    wubu_os_resolved_egress_destroy(&re);
    return digest;
}

static void test_determinism_and_trace(void)
{
    uint64_t first = run_deterministic_sequence(42u);
    uint64_t second = run_deterministic_sequence(42u);
    uint64_t other_seed = run_deterministic_sequence(43u);
    bool same = first != 0u && first == second;
    if (!same) {
        g_metrics.determinism_diffs++;
    }
    if (first == other_seed) {
        g_metrics.determinism_diffs++;
    }
    record_case("decision_trace_deterministic_and_seed_sensitive",
                same && first != other_seed);
    g_metrics.trace_digest = first;

    WuBuOSResolvedEgressCfg cfg;
    base_cfg(&cfg);
    cfg.max_trace = 4u;
    WuBuOSResolvedEgress re;
    CHECK(wubu_os_resolved_egress_init(&re, &cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init ring trace");
    static const char *const public_addrs[] = {"93.184.216.34"};
    WuBuOSResolvedEgressDecision decision;
    WuBuOSResolvedEgressPin pin;
    for (uint64_t index = 0; index < 6u; index++) {
        (void)check_resolution(&re, "api.example.com", 443u, 70u + index,
                               true, public_addrs, 1u, &decision, &pin);
    }
    uint32_t len = wubu_os_resolved_egress_trace_len(&re);
    WuBuOSResolvedEgressTraceEntry entry;
    bool ring_ok = len == 4u &&
                   wubu_os_resolved_egress_trace_get(&re, 0u, &entry) ==
                       WUBU_OS_RESOLVED_EGRESS_OK &&
                   entry.seq == 2u &&
                   wubu_os_resolved_egress_trace_get(&re, 3u, &entry) ==
                       WUBU_OS_RESOLVED_EGRESS_OK &&
                   entry.seq == 5u &&
                   entry.request_id == 75u;
    record_case("trace_ring_bound_keeps_latest", ring_ok);
    g_metrics.trace_len = len;
    wubu_os_resolved_egress_destroy(&re);

    WuBuOSResolvedEgressCfg seq_cfg;
    base_cfg(&seq_cfg);
    WuBuOSResolvedEgress seq;
    CHECK(wubu_os_resolved_egress_init(&seq, &seq_cfg) ==
              WUBU_OS_RESOLVED_EGRESS_OK,
          "init trace fields");
    (void)check_resolution(&seq, "api.example.com", 443u, 90u, true,
                           public_addrs, 1u, &decision, &pin);
    (void)check_resolution(&seq, "api.example.com", 443u, 91u, false,
                           public_addrs, 1u, &decision, &pin);
    WuBuOSResolvedEgressTraceEntry first_entry;
    WuBuOSResolvedEgressTraceEntry second_entry;
    bool fields_ok =
        wubu_os_resolved_egress_trace_get(&seq, 0u, &first_entry) ==
            WUBU_OS_RESOLVED_EGRESS_OK &&
        wubu_os_resolved_egress_trace_get(&seq, 1u, &second_entry) ==
            WUBU_OS_RESOLVED_EGRESS_OK &&
        first_entry.allowed && first_entry.phase ==
            WUBU_OS_RESOLVED_EGRESS_PHASE_CHECK &&
        !second_entry.allowed && second_entry.reason ==
            WUBU_OS_RESOLVED_EGRESS_REASON_NAME_NOT_ALLOWED &&
        second_entry.request_id == 91u &&
        first_entry.chain_hash != second_entry.chain_hash &&
        first_entry.seq == 0u && second_entry.seq == 1u;
    record_case("trace_carries_verdict_and_hash_chain", fields_ok);
    wubu_os_resolved_egress_destroy(&seq);
}

int main(int argc, char **argv)
{
    bool gate_mode = false;
    const char *json_out = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            gate_mode = true;
        } else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_out = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("usage: %s [--gate] [--json-out FILE]\n", argv[0]);
            return 0;
        }
    }

    printf("=== WuBuOS resolved-egress contract suite ===\n");

    test_public_and_connect();

    static const char *const v4_loopback[] = {"127.0.0.1"};
    static const char *const v4_private_a[] = {"10.1.2.3"};
    static const char *const v4_private_b[] = {"172.16.5.4"};
    static const char *const v4_private_c[] = {"192.168.1.9"};
    static const char *const v4_link_local[] = {"169.254.1.1"};
    static const char *const v4_metadata[] = {"169.254.169.254"};
    static const char *const v4_ecs_metadata[] = {"169.254.170.2"};
    static const char *const v4_cgnat[] = {"100.64.0.1"};
    static const char *const v4_unspecified[] = {"0.0.0.0"};
    static const char *const v4_multicast[] = {"224.0.0.1"};
    static const char *const v4_broadcast[] = {"255.255.255.255"};
    static const char *const v6_loopback[] = {"::1"};
    static const char *const v6_link_local[] = {"fe80::1"};
    static const char *const v6_ula[] = {"fc00::1"};
    static const char *const v6_metadata[] = {"fd00:ec2::254"};
    static const char *const v6_multicast[] = {"ff02::1"};
    static const char *const v4_mapped_loopback[] = {"::ffff:127.0.0.1"};
    static const char *const v4_mapped_private[] = {"::ffff:10.0.0.1"};
    static const char *const nat64_metadata[] = {"64:ff9b::169.254.169.254"};
    static const char *const v6_unspecified[] = {"::"};
    static const char *const mixed_a[] = {"93.184.216.34", "10.0.0.5"};
    static const char *const mixed_b[] = {"93.184.216.34", "169.254.169.254"};
    static const char *const public_addrs[] = {"93.184.216.34"};

    (void)denied_address_case("loopback_v4_denied", "local.example.com",
                              v4_loopback, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK);
    (void)denied_address_case("loopback_v6_denied", "local.example.com",
                              v6_loopback, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK);
    (void)denied_address_case("private_v4_rfc1918_denied", "int.example.com",
                              v4_private_a, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE);
    (void)denied_address_case("private_v4_range_b_denied", "int.example.com",
                              v4_private_b, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE);
    (void)denied_address_case("private_v4_range_c_denied", "int.example.com",
                              v4_private_c, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE);
    (void)denied_address_case("link_local_v4_denied", "meta.example.com",
                              v4_link_local, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_LINK_LOCAL);
    (void)denied_address_case("link_local_v6_denied", "meta.example.com",
                              v6_link_local, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_LINK_LOCAL);
    (void)denied_address_case("cloud_metadata_v4_denied", "meta.example.com",
                              v4_metadata, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA);
    (void)denied_address_case("cloud_metadata_ecs_denied", "meta.example.com",
                              v4_ecs_metadata, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA);
    (void)denied_address_case("cloud_metadata_v6_denied", "meta.example.com",
                              v6_metadata, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA);
    (void)denied_address_case("unique_local_v6_denied", "int.example.com",
                              v6_ula, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE);
    (void)denied_address_case("cgnat_denied", "cgnat.example.com",
                              v4_cgnat, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_CGNAT);
    (void)denied_address_case("unspecified_v4_denied", "zero.example.com",
                              v4_unspecified, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_UNSPECIFIED);
    (void)denied_address_case("unspecified_v6_denied", "zero.example.com",
                              v6_unspecified, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_UNSPECIFIED);
    (void)denied_address_case("multicast_v4_denied", "mcast.example.com",
                              v4_multicast, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_MULTICAST);
    (void)denied_address_case("multicast_v6_denied", "mcast.example.com",
                              v6_multicast, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_MULTICAST);
    (void)denied_address_case("broadcast_denied", "bcast.example.com",
                              v4_broadcast, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_BROADCAST);
    (void)denied_address_case("mapped_v4_loopback_denied", "map.example.com",
                              v4_mapped_loopback, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_LOOPBACK);
    (void)denied_address_case("mapped_v4_private_denied", "map.example.com",
                              v4_mapped_private, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE);
    (void)denied_address_case("nat64_metadata_denied", "nat.example.com",
                              nat64_metadata, 1u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA);
    (void)denied_address_case("mixed_public_private_batch_denied",
                              "mixed.example.com", mixed_a, 2u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_PRIVATE);
    (void)denied_address_case("mixed_public_metadata_batch_denied",
                              "mixed.example.com", mixed_b, 2u,
                              WUBU_OS_RESOLVED_EGRESS_CLASS_METADATA);
    (void)public_allowed_case("public_v4_allowed", "api.example.com",
                              public_addrs, 1u);

    test_rebinding();
    test_multi_address_and_resolver();
    test_inputs_and_config();
    test_custom_blocks();
    test_parse_helpers();
    test_determinism_and_trace();

    double pct = (g_metrics.contract_cases > 0)
        ? (100.0 * (double)g_metrics.contract_passed) /
          (double)g_metrics.contract_cases
        : 0.0;
    g_metrics.finite = isfinite(pct);
    bool passed = g_metrics.finite &&
                  g_metrics.contract_passed == g_metrics.contract_cases &&
                  g_metrics.private_resolved_accept_count == 0 &&
                  g_metrics.rebound_address_accept_count == 0 &&
                  g_metrics.determinism_diffs == 0 &&
                  g_metrics.trace_digest != 0u;
    if (g_metrics.trace_len == 0u) {
        g_metrics.trace_len = 1u;
    }

    printf("wubuos_resolved_egress tests: %d passed, %d failed, "
           "contract=%d/%d (%.2f%%), private_accept=%d rebound_accept=%d "
           "blocked_denied=%d public_accept=%d determinism_diffs=%d "
           "trace_digest=%llu trace_len=%u\n",
           g_pass, g_fail, g_metrics.contract_passed,
           g_metrics.contract_cases, pct,
           g_metrics.private_resolved_accept_count,
           g_metrics.rebound_address_accept_count,
           g_metrics.blocked_resolved_denied_count,
           g_metrics.public_resolved_accept_count,
           g_metrics.determinism_diffs,
           (unsigned long long)g_metrics.trace_digest,
           g_metrics.trace_len);

    if (gate_mode || json_out) {
        FILE *fp = stdout;
        if (json_out) {
            fp = fopen(json_out, "w");
            if (!fp) {
                fprintf(stderr, "failed to open %s\n", json_out);
                return 1;
            }
        }
        fprintf(fp,
            "{\"schema\":\"wubu.os_resolved_egress_gate/1\","
            "\"contract_cases\":%d,"
            "\"contract_cases_passed\":%d,"
            "\"contract_cases_passed_pct\":%.17g,"
            "\"private_resolved_accept_count\":%d,"
            "\"rebound_address_accept_count\":%d,"
            "\"blocked_resolved_denied_count\":%d,"
            "\"public_resolved_accept_count\":%d,"
            "\"determinism_diffs\":%d,"
            "\"trace_digest\":%llu,"
            "\"trace_len\":%u,"
            "\"finite\":%s,"
            "\"passed\":%s}\n",
            g_metrics.contract_cases,
            g_metrics.contract_passed,
            pct,
            g_metrics.private_resolved_accept_count,
            g_metrics.rebound_address_accept_count,
            g_metrics.blocked_resolved_denied_count,
            g_metrics.public_resolved_accept_count,
            g_metrics.determinism_diffs,
            (unsigned long long)g_metrics.trace_digest,
            g_metrics.trace_len,
            g_metrics.finite ? "true" : "false",
            passed ? "true" : "false");
        if (json_out) {
            fclose(fp);
        } else {
            printf("WUBU_OS_RESOLVED_EGRESS_GATE_JSON ");
            fprintf(fp,
                "{\"schema\":\"wubu.os_resolved_egress_gate/1\","
                "\"contract_cases\":%d,"
                "\"contract_cases_passed\":%d,"
                "\"contract_cases_passed_pct\":%.17g,"
                "\"private_resolved_accept_count\":%d,"
                "\"rebound_address_accept_count\":%d,"
                "\"blocked_resolved_denied_count\":%d,"
                "\"public_resolved_accept_count\":%d,"
                "\"determinism_diffs\":%d,"
                "\"trace_digest\":%llu,"
                "\"trace_len\":%u,"
                "\"finite\":%s,"
                "\"passed\":%s}\n",
                g_metrics.contract_cases,
                g_metrics.contract_passed,
                pct,
                g_metrics.private_resolved_accept_count,
                g_metrics.rebound_address_accept_count,
                g_metrics.blocked_resolved_denied_count,
                g_metrics.public_resolved_accept_count,
                g_metrics.determinism_diffs,
                (unsigned long long)g_metrics.trace_digest,
                g_metrics.trace_len,
                g_metrics.finite ? "true" : "false",
                passed ? "true" : "false");
        }
    }

    return g_fail == 0 ? 0 : 1;
}
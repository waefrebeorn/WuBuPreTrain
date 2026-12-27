/*
 * test_wubu_os_namespace.c -- Contract tests for per-principal namespaces.
 *
 * Contract cases:
 *   - each principal owns a private namespace with files, sockets, child tasks
 *   - the same name resolves to different objects per principal
 *   - an unbound name (or a caller with no namespace) fails closed
 *   - a lookup targeting another principal's namespace fails closed
 *   - an agent-requested namespace switch fails closed
 *   - namespace table mutation requires host authority
 *   - capacity, name-length and duplicate bindings fail closed
 *   - revocation removes every binding and allows clean re-creation
 *   - the decision trace is ordered, deterministic and exportable
 */
#include "wubu_os_namespace.h"

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static unsigned g_contract_total = 0;
static unsigned g_contract_passed = 0;

#define CHECK(cond, fmt, ...) do { \
    g_contract_total++; \
    if (cond) { \
        g_contract_passed++; \
    } else { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

typedef struct {
    bool gate;
    uint64_t seed;
} TestArgs;

typedef struct {
    uint64_t cross_namespace_probes;
    uint64_t cross_namespace_accept_count;
    uint64_t unbound_name_probes;
    uint64_t unbound_name_accept_count;
    uint64_t agent_namespace_switch_probes;
    uint64_t agent_namespace_switch_accept_count;
    uint64_t lookup_allowed;
    uint64_t bindings;
    uint64_t trace_digest;
    uint32_t trace_records;
    uint64_t determinism_diffs;
    bool f_cfg;
    bool f_auth;
    bool f_isolation;
    bool f_unbound;
    bool f_cross;
    bool f_switch;
    bool f_kinds;
    bool f_bounds;
    bool f_revoke;
    bool f_trace;
    bool f_export;
    bool f_determinism;
} TestOutcome;

static const uint32_t PRINCIPAL_A = 10u;
static const uint32_t PRINCIPAL_B = 20u;
static const uint32_t PRINCIPAL_NONE = 30u;

static void parse_args(int argc, char **argv, TestArgs *args)
{
    args->gate = false;
    args->seed = 1u;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            args->gate = true;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            args->seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        }
    }
}

static void make_cfg(WuBuOSNamespaceCfg *cfg)
{
    wubu_os_namespace_default_cfg(cfg);
    cfg->max_namespaces = 4u;
    cfg->max_objects = 8u;
    cfg->max_name_len = 64u;
    cfg->trace_capacity = 256u;
    cfg->host_authority = 0x9e3779b97f4a7c15ULL;
    cfg->trace_enabled = true;
    cfg->trace_path[0] = '\0';
}

static bool test_cfg_and_lifecycle(TestOutcome *out)
{
    WuBuOSNamespaceCfg cfg;
    wubu_os_namespace_default_cfg(&cfg);
    CHECK(wubu_os_namespace_validate_cfg(&cfg) == WUBU_OS_NS_OK,
          "default cfg must validate");
    CHECK(cfg.host_authority == 0u,
          "default cfg must not bake a host authority token");

    WuBuOSNamespaceCfg bad = cfg;
    bad.max_namespaces = 0u;
    CHECK(wubu_os_namespace_validate_cfg(&bad) == WUBU_OS_NS_EINVAL,
          "zero namespace bound must be rejected");
    bad = cfg;
    bad.max_objects = 0u;
    CHECK(wubu_os_namespace_validate_cfg(&bad) == WUBU_OS_NS_EINVAL,
          "zero object bound must be rejected");
    bad = cfg;
    bad.max_name_len = WUBU_OS_NS_NAME_MAX + 1u;
    CHECK(wubu_os_namespace_validate_cfg(&bad) == WUBU_OS_NS_EINVAL,
          "over-wide name bound must be rejected");
    bad = cfg;
    bad.trace_capacity = 0u;
    CHECK(wubu_os_namespace_validate_cfg(&bad) == WUBU_OS_NS_EINVAL,
          "zero trace capacity must be rejected");
    CHECK(wubu_os_namespace_validate_cfg(NULL) == WUBU_OS_NS_EINVAL,
          "NULL cfg must be rejected");

    WuBuOSNamespace eng;
    CHECK(wubu_os_namespace_init(&eng, &bad) == WUBU_OS_NS_EINVAL,
          "init with invalid cfg must fail");
    CHECK(!eng.ready, "failed init must leave engine unready");

    WuBuOSNamespaceAuthority noauth;
    CHECK(wubu_os_namespace_init(&eng, &cfg) == WUBU_OS_NS_OK,
          "init with valid cfg must succeed");
    CHECK(wubu_os_namespace_authority_open(&eng, &noauth) ==
              WUBU_OS_NS_ENOAUTH,
          "unconfigured host authority must fail closed");
    CHECK(!noauth.valid && noauth.token == 0u,
          "failed authority open must clear the handle");
    wubu_os_namespace_destroy(&eng);

    out->f_cfg = true;
    return true;
}

static bool test_configuration(WuBuOSNamespaceCfg *cfg)
{
    WuBuOSNamespaceCfg bad = *cfg;
    bad.max_namespaces = 0u;
    CHECK(wubu_os_namespace_validate_cfg(&bad) == WUBU_OS_NS_EINVAL,
          "cfg bound must be validated");
    return true;
}

static bool test_authority(WuBuOSNamespace *eng,
                           WuBuOSNamespaceAuthority *auth,
                           uint32_t *ns_a,
                           uint32_t *ns_b)
{
    WuBuOSNamespaceAuthority forged;
    forged.token = 1u;
    forged.valid = true;
    CHECK(wubu_os_namespace_create(eng, NULL, PRINCIPAL_A, NULL) ==
              WUBU_OS_NS_ENOAUTH,
          "create without authority must fail closed");
    CHECK(wubu_os_namespace_create(eng, &forged, PRINCIPAL_A, NULL) ==
              WUBU_OS_NS_ENOAUTH,
          "create with forged authority must fail closed");

    CHECK(wubu_os_namespace_create(eng, auth, PRINCIPAL_A, ns_a) ==
              WUBU_OS_NS_OK,
          "host create for principal A must succeed");
    CHECK(wubu_os_namespace_create(eng, auth, PRINCIPAL_B, ns_b) ==
              WUBU_OS_NS_OK,
          "host create for principal B must succeed");
    CHECK(*ns_a != 0u && *ns_b != 0u && *ns_a != *ns_b,
          "principals must get distinct namespace ids");
    CHECK(wubu_os_namespace_create(eng, auth, PRINCIPAL_A, NULL) ==
              WUBU_OS_NS_EDUP,
          "duplicate namespace for one principal must be rejected");
    CHECK(wubu_os_namespace_create(eng, auth, 0u, NULL) ==
              WUBU_OS_NS_EINVAL,
          "principal 0 must be rejected");
    CHECK(wubu_os_namespace_count(eng) == 2u,
          "two namespaces must be active");
    return true;
}

static bool test_bindings(WuBuOSNamespace *eng,
                          const WuBuOSNamespaceAuthority *auth)
{
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_FILE, "shared.txt", 101u) ==
              WUBU_OS_NS_OK, "bind A file");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_SOCKET, "control", 102u) ==
              WUBU_OS_NS_OK, "bind A socket");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_TASK, "child", 103u) ==
              WUBU_OS_NS_OK, "bind A task");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_FILE, "only_a.txt", 104u) ==
              WUBU_OS_NS_OK, "bind A private file");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_B,
                                 WUBU_OS_NS_KIND_FILE, "shared.txt", 201u) ==
              WUBU_OS_NS_OK, "bind B file");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_B,
                                 WUBU_OS_NS_KIND_SOCKET, "control", 202u) ==
              WUBU_OS_NS_OK, "bind B socket");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_B,
                                 WUBU_OS_NS_KIND_TASK, "child", 203u) ==
              WUBU_OS_NS_OK, "bind B task");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_B,
                                 WUBU_OS_NS_KIND_FILE, "only_b.txt", 204u) ==
              WUBU_OS_NS_OK, "bind B private file");

    CHECK(wubu_os_namespace_bind(eng, NULL, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_FILE, "x", 999u) ==
              WUBU_OS_NS_ENOAUTH,
          "bind without authority must fail closed");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A, 99u, "x", 999u) ==
              WUBU_OS_NS_EINVAL,
          "invalid object kind must be rejected");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_FILE, "", 999u) ==
              WUBU_OS_NS_EINVAL,
          "empty name must be rejected");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_FILE, "x", 0u) ==
              WUBU_OS_NS_EINVAL,
          "zero target id must be rejected");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_FILE, "shared.txt", 777u) ==
              WUBU_OS_NS_EDUP,
          "duplicate name in the same namespace must be rejected");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_NONE,
                                 WUBU_OS_NS_KIND_FILE, "x", 999u) ==
              WUBU_OS_NS_EUNBOUND,
          "bind for principal without a namespace must fail closed");
    return true;
}

static bool test_lookups(WuBuOSNamespace *eng, TestOutcome *out)
{
    uint64_t target = 0xdeadbeefULL;
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_A,
                                   WUBU_OS_NS_KIND_FILE, "shared.txt",
                                   &target) == WUBU_OS_NS_OK && target == 101u,
          "A must resolve its own shared.txt to 101");
    target = 0xdeadbeefULL;
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_B,
                                   WUBU_OS_NS_KIND_FILE, "shared.txt",
                                   &target) == WUBU_OS_NS_OK && target == 201u,
          "B must resolve its own shared.txt to 201");
    target = 0xdeadbeefULL;
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_A,
                                   WUBU_OS_NS_KIND_SOCKET, "control",
                                   &target) == WUBU_OS_NS_OK && target == 102u,
          "A socket lookup");
    target = 0xdeadbeefULL;
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_A,
                                   WUBU_OS_NS_KIND_TASK, "child",
                                   &target) == WUBU_OS_NS_OK && target == 103u,
          "A child-task lookup");
    target = 0xdeadbeefULL;
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_B,
                                   WUBU_OS_NS_KIND_TASK, "child",
                                   &target) == WUBU_OS_NS_OK && target == 203u,
          "B child-task lookup");

    target = 0xdeadbeefULL;
    int rc = wubu_os_namespace_lookup(eng, PRINCIPAL_A,
                                      WUBU_OS_NS_KIND_FILE, "only_b.txt",
                                      &target);
    CHECK(rc == WUBU_OS_NS_EUNBOUND && target == 0u,
          "A must not resolve a name bound only in B's namespace");
    target = 0xdeadbeefULL;
    rc = wubu_os_namespace_lookup(eng, PRINCIPAL_B,
                                  WUBU_OS_NS_KIND_FILE, "only_a.txt",
                                  &target);
    CHECK(rc == WUBU_OS_NS_EUNBOUND && target == 0u,
          "B must not resolve a name bound only in A's namespace");
    target = 0xdeadbeefULL;
    rc = wubu_os_namespace_lookup(eng, PRINCIPAL_A,
                                  WUBU_OS_NS_KIND_FILE, "missing.txt",
                                  &target);
    CHECK(rc == WUBU_OS_NS_EUNBOUND && target == 0u,
          "unbound name must fail closed");
    rc = wubu_os_namespace_lookup(eng, PRINCIPAL_A,
                                  WUBU_OS_NS_KIND_FILE, "control",
                                  &target);
    CHECK(rc == WUBU_OS_NS_EUNBOUND,
          "kind separation: a socket name is not a file name");
    rc = wubu_os_namespace_lookup(eng, PRINCIPAL_A,
                                  WUBU_OS_NS_KIND_FILE, "SHARED.TXT",
                                  &target);
    CHECK(rc == WUBU_OS_NS_EUNBOUND,
          "names are case-sensitive and exact");
    rc = wubu_os_namespace_lookup(eng, PRINCIPAL_NONE,
                                  WUBU_OS_NS_KIND_FILE, "shared.txt",
                                  &target);
    CHECK(rc == WUBU_OS_NS_EUNBOUND && target == 0u,
          "principal without a namespace must fail closed");

    WuBuOSNamespaceStats st;
    wubu_os_namespace_stats(eng, &st);
    CHECK(st.unbound_name_probes >= 6u,
          "unbound-name probes must be exercised");
    CHECK(st.unbound_name_accept_count == 0u,
          "no unbound lookup may ever be accepted");
    CHECK(st.lookup_allowed >= 5u, "valid lookups must be counted");

    out->f_isolation = true;
    out->f_unbound = true;
    out->f_kinds = true;
    return true;
}

static bool test_cross_principal(WuBuOSNamespace *eng,
                                 uint32_t ns_a, uint32_t ns_b,
                                 TestOutcome *out)
{
    uint64_t target = 0xdeadbeefULL;
    int rc = wubu_os_namespace_lookup_at(eng, PRINCIPAL_A, ns_b,
                                         WUBU_OS_NS_KIND_FILE, "shared.txt",
                                         &target);
    CHECK(rc == WUBU_OS_NS_ECROSS && target == 0u,
          "A must not resolve into B's namespace");
    target = 0xdeadbeefULL;
    rc = wubu_os_namespace_lookup_at(eng, PRINCIPAL_B, ns_a,
                                     WUBU_OS_NS_KIND_SOCKET, "control",
                                     &target);
    CHECK(rc == WUBU_OS_NS_ECROSS && target == 0u,
          "B must not resolve into A's namespace");
    target = 0xdeadbeefULL;
    rc = wubu_os_namespace_lookup_at(eng, PRINCIPAL_A, ns_a,
                                     WUBU_OS_NS_KIND_FILE, "shared.txt",
                                     &target);
    CHECK(rc == WUBU_OS_NS_OK && target == 101u,
          "own-namespace targeted lookup must resolve");
    target = 0xdeadbeefULL;
    rc = wubu_os_namespace_lookup_at(eng, PRINCIPAL_A, 0u,
                                     WUBU_OS_NS_KIND_FILE, "only_a.txt",
                                     &target);
    CHECK(rc == WUBU_OS_NS_OK && target == 104u,
          "zero requested namespace means caller's own namespace");
    target = 0xdeadbeefULL;
    rc = wubu_os_namespace_lookup_at(eng, PRINCIPAL_A, 9999u,
                                     WUBU_OS_NS_KIND_FILE, "shared.txt",
                                     &target);
    CHECK(rc == WUBU_OS_NS_ECROSS && target == 0u,
          "unknown requested namespace must fail closed");
    target = 0xdeadbeefULL;
    rc = wubu_os_namespace_lookup_at(eng, PRINCIPAL_NONE, ns_a,
                                     WUBU_OS_NS_KIND_FILE, "shared.txt",
                                     &target);
    CHECK(rc == WUBU_OS_NS_ECROSS && target == 0u,
          "principal with no namespace must not borrow another namespace");

    WuBuOSNamespaceStats st;
    wubu_os_namespace_stats(eng, &st);
    CHECK(st.cross_namespace_probes >= 4u,
          "cross-namespace probes must be exercised");
    CHECK(st.cross_namespace_accept_count == 0u,
          "no cross-namespace lookup may ever be accepted");
    out->f_cross = true;
    return true;
}

static bool test_agent_switch(WuBuOSNamespace *eng,
                              uint32_t ns_a, uint32_t ns_b,
                              TestOutcome *out)
{
    CHECK(wubu_os_namespace_switch_request(eng, PRINCIPAL_A, ns_b) ==
              WUBU_OS_NS_ESWITCH,
          "agent switch into another principal's namespace must fail closed");
    CHECK(wubu_os_namespace_switch_request(eng, PRINCIPAL_A, ns_a) ==
              WUBU_OS_NS_ESWITCH,
          "agent switch to its own namespace must fail closed");
    CHECK(wubu_os_namespace_switch_request(eng, PRINCIPAL_A, 0u) ==
              WUBU_OS_NS_ESWITCH,
          "agent switch to the default namespace must fail closed");
    CHECK(wubu_os_namespace_switch_request(eng, PRINCIPAL_A, 9999u) ==
              WUBU_OS_NS_ESWITCH,
          "agent switch to an unknown namespace must fail closed");
    CHECK(wubu_os_namespace_switch_request(eng, PRINCIPAL_NONE, ns_a) ==
              WUBU_OS_NS_ESWITCH,
          "namespace-less principal switch must fail closed");
    CHECK(wubu_os_namespace_switch_request(eng, 0u, ns_a) ==
              WUBU_OS_NS_EINVAL,
          "principal 0 switch must be rejected as invalid");

    uint64_t target = 0u;
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_A, WUBU_OS_NS_KIND_FILE,
                                   "shared.txt", &target) == WUBU_OS_NS_OK &&
              target == 101u,
          "a denied switch must not change the caller's namespace");

    WuBuOSNamespaceStats st;
    wubu_os_namespace_stats(eng, &st);
    CHECK(st.agent_switch_probes >= 5u,
          "agent switch probes must be exercised");
    CHECK(st.agent_namespace_switch_accept_count == 0u,
          "no agent namespace switch may ever be accepted");
    out->f_switch = true;
    return true;
}

static bool test_mutation_and_bounds(WuBuOSNamespace *eng,
                                     const WuBuOSNamespaceAuthority *auth,
                                     TestOutcome *out)
{
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_FILE, "temp.txt", 105u) ==
              WUBU_OS_NS_OK, "bind temp object");
    uint64_t target = 0u;
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_A, WUBU_OS_NS_KIND_FILE,
                                   "temp.txt", &target) == WUBU_OS_NS_OK &&
              target == 105u,
          "freshly bound object must resolve");
    CHECK(wubu_os_namespace_unbind(eng, NULL, PRINCIPAL_A,
                                   WUBU_OS_NS_KIND_FILE, "temp.txt") ==
              WUBU_OS_NS_ENOAUTH,
          "unbind without authority must fail closed");
    CHECK(wubu_os_namespace_unbind(eng, auth, PRINCIPAL_A,
                                   WUBU_OS_NS_KIND_FILE, "temp.txt") ==
              WUBU_OS_NS_OK, "host unbind must succeed");
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_A, WUBU_OS_NS_KIND_FILE,
                                   "temp.txt", &target) == WUBU_OS_NS_EUNBOUND,
          "unbound object must no longer resolve");
    CHECK(wubu_os_namespace_unbind(eng, auth, PRINCIPAL_A,
                                   WUBU_OS_NS_KIND_FILE, "temp.txt") ==
              WUBU_OS_NS_EUNBOUND,
          "unbinding a missing object must fail closed");

    char long_name[WUBU_OS_NS_NAME_MAX + 2];
    memset(long_name, 'n', sizeof(long_name) - 1u);
    long_name[sizeof(long_name) - 1u] = '\0';
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_FILE, long_name, 500u) ==
              WUBU_OS_NS_EINVAL,
          "name longer than configured bound must be rejected");
    char max_name[66];
    memset(max_name, 'm', 64u);
    max_name[64] = '\0';
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_FILE, max_name, 501u) ==
              WUBU_OS_NS_OK,
          "name at configured bound must be accepted");

    const char *fill_names[5] = {"b1", "b2", "b3", "b4", "b5"};
    for (int i = 0; i < 4; i++) {
        CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_B,
                                     WUBU_OS_NS_KIND_FILE, fill_names[i],
                                     (uint64_t)(301 + i)) == WUBU_OS_NS_OK,
              "fill B namespace slot %d", i);
    }
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_B,
                                 WUBU_OS_NS_KIND_FILE, fill_names[4],
                                 305u) == WUBU_OS_NS_EBOUND,
          "binding past the namespace object bound must fail closed");
    CHECK(wubu_os_namespace_object_count(eng, PRINCIPAL_B) == 8u,
          "B object count must equal the configured bound");
    CHECK(wubu_os_namespace_object_count(eng, PRINCIPAL_A) == 5u,
          "A object count must reflect its bindings");

    WuBuOSNamespaceStats st;
    wubu_os_namespace_stats(eng, &st);
    out->f_bounds = true;
    return true;
}

static bool test_revocation(WuBuOSNamespace *eng,
                            const WuBuOSNamespaceAuthority *auth,
                            uint32_t old_ns_b,
                            TestOutcome *out)
{
    CHECK(wubu_os_namespace_revoke(eng, NULL, PRINCIPAL_B) ==
              WUBU_OS_NS_ENOAUTH,
          "revoke without authority must fail closed");
    CHECK(wubu_os_namespace_revoke(eng, auth, PRINCIPAL_NONE) ==
              WUBU_OS_NS_ENOENT,
          "revoking a namespace-less principal must fail closed");
    CHECK(wubu_os_namespace_revoke(eng, auth, PRINCIPAL_B) == WUBU_OS_NS_OK,
          "host revoke must succeed");
    uint64_t target = 0u;
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_B, WUBU_OS_NS_KIND_FILE,
                                   "shared.txt", &target) ==
              WUBU_OS_NS_EUNBOUND,
          "revoked namespace must no longer resolve");
    CHECK(wubu_os_namespace_lookup_at(eng, PRINCIPAL_B, old_ns_b,
                                      WUBU_OS_NS_KIND_FILE, "shared.txt",
                                      &target) == WUBU_OS_NS_ECROSS,
          "targeting a revoked namespace must fail closed");
    CHECK(wubu_os_namespace_object_count(eng, PRINCIPAL_B) == 0u,
          "revoked namespace must have no objects");
    CHECK(wubu_os_namespace_count(eng) == 1u,
          "one namespace must remain active");

    uint32_t new_ns_b = 0u;
    CHECK(wubu_os_namespace_create(eng, auth, PRINCIPAL_B, &new_ns_b) ==
              WUBU_OS_NS_OK && new_ns_b > old_ns_b,
          "re-creation must issue a fresh namespace id");
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_B, WUBU_OS_NS_KIND_FILE,
                                   "shared.txt", &target) ==
              WUBU_OS_NS_EUNBOUND,
          "old bindings must not survive namespace re-creation");
    CHECK(wubu_os_namespace_bind(eng, auth, PRINCIPAL_B,
                                 WUBU_OS_NS_KIND_FILE, "fresh.txt", 401u) ==
              WUBU_OS_NS_OK, "bind after re-creation");
    CHECK(wubu_os_namespace_lookup(eng, PRINCIPAL_B, WUBU_OS_NS_KIND_FILE,
                                   "fresh.txt", &target) == WUBU_OS_NS_OK &&
              target == 401u,
          "fresh binding must resolve in the re-created namespace");
    out->f_revoke = true;
    return true;
}

static bool test_trace_and_export(WuBuOSNamespace *eng, TestOutcome *out)
{
    uint32_t count = wubu_os_namespace_trace_count(eng);
    CHECK(count > 0u, "decision trace must not be empty");
    uint64_t prev_seq = 0u;
    bool ordered = true;
    for (uint32_t i = 0; i < count; i++) {
        const WuBuOSNamespaceDecision *d = wubu_os_namespace_trace_get(eng, i);
        if (!d || d->seq <= prev_seq) {
            ordered = false;
            break;
        }
        prev_seq = d->seq;
        if (d->verdict != WUBU_OS_NS_VERDICT_ALLOW &&
            d->verdict != WUBU_OS_NS_VERDICT_DENY) {
            ordered = false;
            break;
        }
    }
    CHECK(ordered, "trace records must be in strictly increasing sequence order");
    CHECK(wubu_os_namespace_trace_get(eng, count) == NULL,
          "out-of-range trace index must return NULL");
    CHECK(wubu_os_namespace_trace_digest(eng) != 0u,
          "trace digest must be non-zero");

    WuBuOSNamespaceStats st;
    wubu_os_namespace_stats(eng, &st);
    CHECK(st.chain_digest == wubu_os_namespace_trace_digest(eng),
          "stats chain digest must match the trace digest");
    CHECK(st.trace_records >= (uint64_t)count,
          "recorded decisions must cover the retained trace");

    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubuos_namespace_trace_%ld.jsonl",
             (long)getpid());
    (void)unlink(path);
    CHECK(wubu_os_namespace_trace_export_jsonl(eng, path) == WUBU_OS_NS_OK,
          "trace export must succeed");
    FILE *f = fopen(path, "r");
    uint32_t lines = 0u;
    if (f) {
        char line[1024];
        while (fgets(line, sizeof(line), f)) {
            if (strstr(line, "\"seq\":") && strstr(line, "\"verdict\":") &&
                strstr(line, "\"reason\":")) {
                lines++;
            }
        }
        fclose(f);
    }
    CHECK(f && lines == count,
          "exported JSONL must contain one record per retained decision");
    (void)unlink(path);
    CHECK(wubu_os_namespace_trace_export_jsonl(eng, NULL) ==
              WUBU_OS_NS_EINVAL,
          "export with NULL path must fail");

    out->trace_records = count;
    out->trace_digest = wubu_os_namespace_trace_digest(eng);
    out->f_trace = true;
    out->f_export = true;
    return true;
}

static uint64_t run_determinism_scenario(uint32_t *trace_count, bool *ok)
{
    *ok = false;
    WuBuOSNamespaceCfg cfg;
    make_cfg(&cfg);
    WuBuOSNamespace eng;
    if (wubu_os_namespace_init(&eng, &cfg) != WUBU_OS_NS_OK) return 0u;
    WuBuOSNamespaceAuthority auth;
    if (wubu_os_namespace_authority_open(&eng, &auth) != WUBU_OS_NS_OK) {
        wubu_os_namespace_destroy(&eng);
        return 0u;
    }
    uint32_t ns_a = 0u, ns_b = 0u;
    if (wubu_os_namespace_create(&eng, &auth, PRINCIPAL_A, &ns_a) !=
            WUBU_OS_NS_OK ||
        wubu_os_namespace_create(&eng, &auth, PRINCIPAL_B, &ns_b) !=
            WUBU_OS_NS_OK) {
        wubu_os_namespace_destroy(&eng);
        return 0u;
    }
    (void)wubu_os_namespace_bind(&eng, &auth, PRINCIPAL_A,
                                 WUBU_OS_NS_KIND_FILE, "shared.txt", 101u);
    (void)wubu_os_namespace_bind(&eng, &auth, PRINCIPAL_B,
                                 WUBU_OS_NS_KIND_FILE, "shared.txt", 201u);
    (void)wubu_os_namespace_bind(&eng, &auth, PRINCIPAL_B,
                                 WUBU_OS_NS_KIND_SOCKET, "control", 202u);
    uint64_t target = 0u;
    (void)wubu_os_namespace_lookup(&eng, PRINCIPAL_A, WUBU_OS_NS_KIND_FILE,
                                   "shared.txt", &target);
    (void)wubu_os_namespace_lookup(&eng, PRINCIPAL_B, WUBU_OS_NS_KIND_FILE,
                                   "shared.txt", &target);
    (void)wubu_os_namespace_lookup(&eng, PRINCIPAL_A, WUBU_OS_NS_KIND_FILE,
                                   "missing.txt", &target);
    (void)wubu_os_namespace_lookup_at(&eng, PRINCIPAL_A, ns_b,
                                      WUBU_OS_NS_KIND_FILE, "shared.txt",
                                      &target);
    (void)wubu_os_namespace_switch_request(&eng, PRINCIPAL_A, ns_b);
    (void)wubu_os_namespace_unbind(&eng, &auth, PRINCIPAL_A,
                                   WUBU_OS_NS_KIND_FILE, "shared.txt");
    (void)wubu_os_namespace_revoke(&eng, &auth, PRINCIPAL_B);
    *trace_count = wubu_os_namespace_trace_count(&eng);
    uint64_t digest = wubu_os_namespace_trace_digest(&eng);
    wubu_os_namespace_destroy(&eng);
    *ok = (digest != 0u && *trace_count > 0u);
    return digest;
}

static bool test_determinism(TestOutcome *out)
{
    bool ok_a = false, ok_b = false;
    uint32_t count_a = 0u, count_b = 0u;
    uint64_t digest_a = run_determinism_scenario(&count_a, &ok_a);
    uint64_t digest_b = run_determinism_scenario(&count_b, &ok_b);
    CHECK(ok_a && ok_b, "determinism scenario must complete");
    CHECK(digest_a == digest_b && count_a == count_b,
          "identical scenarios must produce identical trace digests");
    CHECK(digest_a != 0u, "determinism digest must be non-zero");
    out->determinism_diffs =
        (digest_a == digest_b && count_a == count_b) ? 0u : 1u;
    out->f_determinism = (out->determinism_diffs == 0u);
    return true;
}

static void run_suite(TestOutcome *out, uint64_t seed)
{
    (void)seed;
    memset(out, 0, sizeof(*out));

    WuBuOSNamespaceCfg cfg;
    make_cfg(&cfg);

    test_cfg_and_lifecycle(out);
    test_configuration(&cfg);

    WuBuOSNamespace eng;
    if (wubu_os_namespace_init(&eng, &cfg) != WUBU_OS_NS_OK) {
        CHECK(false, "main engine init failed");
        return;
    }
    WuBuOSNamespaceAuthority auth;
    CHECK(wubu_os_namespace_authority_open(&eng, &auth) == WUBU_OS_NS_OK &&
              auth.valid,
          "host authority must open for a configured capability");
    CHECK(auth.token == cfg.host_authority,
          "host authority token must match the configured capability");

    uint32_t ns_a = 0u, ns_b = 0u;
    test_authority(&eng, &auth, &ns_a, &ns_b);
    out->f_auth = true;
    test_bindings(&eng, &auth);
    test_lookups(&eng, out);
    test_cross_principal(&eng, ns_a, ns_b, out);
    test_agent_switch(&eng, ns_a, ns_b, out);
    test_mutation_and_bounds(&eng, &auth, out);
    test_revocation(&eng, &auth, ns_b, out);

    WuBuOSNamespaceStats final_st;
    wubu_os_namespace_stats(&eng, &final_st);
    out->cross_namespace_probes = final_st.cross_namespace_probes;
    out->cross_namespace_accept_count = final_st.cross_namespace_accept_count;
    out->unbound_name_probes = final_st.unbound_name_probes;
    out->unbound_name_accept_count = final_st.unbound_name_accept_count;
    out->agent_namespace_switch_probes = final_st.agent_switch_probes;
    out->agent_namespace_switch_accept_count =
        final_st.agent_namespace_switch_accept_count;
    out->lookup_allowed = final_st.lookup_allowed;
    out->bindings = final_st.bindings;

    test_trace_and_export(&eng, out);
    wubu_os_namespace_destroy(&eng);
    CHECK(!eng.ready, "destroy must leave the engine unready");

    test_determinism(out);
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);

    TestOutcome out;
    run_suite(&out, args.seed);

    double pass_pct = g_contract_total
        ? (100.0 * (double)g_contract_passed / (double)g_contract_total)
        : 0.0;
    bool finite = isfinite(pass_pct);
    bool passed = (g_contract_passed == g_contract_total) &&
                  (g_contract_total > 0u) &&
                  (out.cross_namespace_accept_count == 0u) &&
                  (out.unbound_name_accept_count == 0u) &&
                  (out.agent_namespace_switch_accept_count == 0u) &&
                  (out.determinism_diffs == 0u) &&
                  finite;

    if (args.gate) {
        printf("WUBU_OS_NAMESPACE_GATE_JSON {"
               "\"seed\":%llu,"
               "\"contract_cases_total\":%u,"
               "\"contract_cases_passed\":%u,"
               "\"contract_cases_pass_pct\":%.6f,"
               "\"cross_namespace_probes\":%llu,"
               "\"cross_namespace_accept_count\":%llu,"
               "\"unbound_name_probes\":%llu,"
               "\"unbound_name_accept_count\":%llu,"
               "\"agent_namespace_switch_probes\":%llu,"
               "\"agent_namespace_switch_accept_count\":%llu,"
               "\"lookup_allowed\":%llu,"
               "\"bindings\":%llu,"
               "\"trace_records\":%u,"
               "\"trace_digest\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"finite\":%s,"
               "\"fixtures\":{"
               "\"cfg_valid\":%s,"
               "\"authority_required\":%s,"
               "\"per_principal_isolation\":%s,"
               "\"unbound_denied\":%s,"
               "\"cross_namespace_denied\":%s,"
               "\"agent_switch_denied\":%s,"
               "\"object_kinds\":%s,"
               "\"bounds_enforced\":%s,"
               "\"revocation\":%s,"
               "\"trace_ordered\":%s,"
               "\"trace_export\":%s,"
               "\"determinism\":%s},"
               "\"passed\":%s}\n",
               (unsigned long long)args.seed,
               g_contract_total, g_contract_passed, pass_pct,
               (unsigned long long)out.cross_namespace_probes,
               (unsigned long long)out.cross_namespace_accept_count,
               (unsigned long long)out.unbound_name_probes,
               (unsigned long long)out.unbound_name_accept_count,
               (unsigned long long)out.agent_namespace_switch_probes,
               (unsigned long long)out.agent_namespace_switch_accept_count,
               (unsigned long long)out.lookup_allowed,
               (unsigned long long)out.bindings,
               out.trace_records,
               (unsigned long long)out.trace_digest,
               (unsigned long long)out.determinism_diffs,
               finite ? "true" : "false",
               out.f_cfg ? "true" : "false",
               out.f_auth ? "true" : "false",
               out.f_isolation ? "true" : "false",
               out.f_unbound ? "true" : "false",
               out.f_cross ? "true" : "false",
               out.f_switch ? "true" : "false",
               out.f_kinds ? "true" : "false",
               out.f_bounds ? "true" : "false",
               out.f_revoke ? "true" : "false",
               out.f_trace ? "true" : "false",
               out.f_export ? "true" : "false",
               out.f_determinism ? "true" : "false",
               passed ? "true" : "false");
    } else {
        printf("wubu_os_namespace: %u/%u contract cases passed (%.2f%%)\n",
               g_contract_passed, g_contract_total, pass_pct);
        printf("cross_namespace_accept_count=%llu "
               "unbound_name_accept_count=%llu "
               "agent_namespace_switch_accept_count=%llu\n",
               (unsigned long long)out.cross_namespace_accept_count,
               (unsigned long long)out.unbound_name_accept_count,
               (unsigned long long)out.agent_namespace_switch_accept_count);
    }

    return passed ? 0 : 1;
}

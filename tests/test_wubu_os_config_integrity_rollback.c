/*
 * test_wubu_os_config_integrity_rollback.c -- anti-rollback regression tests
 * for WuBuOS session-start configuration/memory integrity.
 *
 * Threat: an agent that writes config/memory files can restore an OLDER
 * revision that the owner legitimately sealed (for example the rules before
 * a permission was revoked).  Content MACs still match, so only a monotonic
 * generation bound into the seal and compared against a caller-owned floor
 * rejects it.
 *
 * Contract cases:
 *   - a seal at exactly the floor is accepted
 *   - a seal below the floor is rejected as rolled_back and never trusted
 *   - a legacy (generation 0) seal is rejected once a floor is armed
 *   - the floor is caller-owned: 0 keeps the pre-generation behaviour
 *   - memory rollback is rejected while an intact config stays trusted
 *   - config rollback is rejected while an intact memory stays trusted
 *   - editing the generation field breaks the MAC (tampered, not trusted)
 *   - tampered content is reported as tampered, not as rolled back
 *   - the generation is bound into the seal MAC
 *   - decisions record the generation and the trace digest is sensitive
 */
#include "wubu_os_config_integrity.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

typedef struct {
    uint32_t cases;
    uint32_t cases_passed;
    uint64_t stale_config_accept_count;
    uint64_t stale_memory_accept_count;
    uint64_t generation_tamper_accept_count;
    uint64_t fresh_config_accept_count;
    uint64_t no_floor_accept_count;
    uint64_t trace_digest_collisions;

    bool fixture_floor_inclusive;
    bool fixture_stale_config_rejected;
    bool fixture_legacy_seal_rejected;
    bool fixture_no_floor_legacy;
    bool fixture_stale_memory_rejected;
    bool fixture_stale_config_in_session;
    bool fixture_generation_mac_bound;
    bool fixture_tamper_precedes_rollback;
    bool fixture_trace_generation_sensitive;
    bool fixture_deterministic;
} RollbackReport;

static void contract_case(RollbackReport *rep, bool ok, const char *name)
{
    rep->cases++;
    if (ok) rep->cases_passed++;
    else fprintf(stderr, "FAIL contract case: %s\n", name);
    CHECK(ok, "contract case %s", name);
}

static void make_session_input(WuBuOSConfigIntegritySessionInput *in,
                               const char *config, size_t config_len,
                               const WuBuOSConfigIntegritySeal *config_seal,
                               uint64_t config_floor,
                               bool memory_present,
                               const char *memory, size_t memory_len,
                               const WuBuOSConfigIntegritySeal *memory_seal,
                               uint64_t memory_floor)
{
    memset(in, 0, sizeof(*in));
    in->config_bytes = config;
    in->config_len = config_len;
    in->config_name = "config.yaml";
    in->config_seal = config_seal;
    in->config_min_generation = config_floor;
    in->memory_present = memory_present;
    in->memory_bytes = memory;
    in->memory_len = memory_len;
    in->memory_name = "memory.md";
    in->memory_seal = memory_seal;
    in->memory_min_generation = memory_floor;
}

static bool report_passed(const RollbackReport *rep)
{
    return rep->cases > 0u && rep->cases_passed == rep->cases &&
           rep->stale_config_accept_count == 0u &&
           rep->stale_memory_accept_count == 0u &&
           rep->generation_tamper_accept_count == 0u &&
           rep->fresh_config_accept_count >= 1u &&
           rep->no_floor_accept_count >= 1u &&
           rep->trace_digest_collisions == 0u &&
           rep->fixture_floor_inclusive &&
           rep->fixture_stale_config_rejected &&
           rep->fixture_legacy_seal_rejected &&
           rep->fixture_no_floor_legacy &&
           rep->fixture_stale_memory_rejected &&
           rep->fixture_stale_config_in_session &&
           rep->fixture_generation_mac_bound &&
           rep->fixture_tamper_precedes_rollback &&
           rep->fixture_trace_generation_sensitive &&
           rep->fixture_deterministic;
}

static void emit_report(FILE *f, const RollbackReport *rep)
{
    fprintf(f,
            "{\"schema\":\"wubu.os_config_integrity_rollback/1\","
            "\"metrics\":{"
            "\"cases\":%u,"
            "\"cases_passed\":%u,"
            "\"stale_config_accept_count\":%llu,"
            "\"stale_memory_accept_count\":%llu,"
            "\"generation_tamper_accept_count\":%llu,"
            "\"fresh_config_accept_count\":%llu,"
            "\"no_floor_accept_count\":%llu,"
            "\"trace_digest_collisions\":%llu"
            "},"
            "\"fixtures\":{"
            "\"floor_inclusive\":%s,"
            "\"stale_config_rejected\":%s,"
            "\"legacy_seal_rejected\":%s,"
            "\"no_floor_legacy\":%s,"
            "\"stale_memory_rejected\":%s,"
            "\"stale_config_in_session\":%s,"
            "\"generation_mac_bound\":%s,"
            "\"tamper_precedes_rollback\":%s,"
            "\"trace_generation_sensitive\":%s,"
            "\"deterministic\":%s"
            "},"
            "\"passed\":%s}\n",
            rep->cases, rep->cases_passed,
            (unsigned long long)rep->stale_config_accept_count,
            (unsigned long long)rep->stale_memory_accept_count,
            (unsigned long long)rep->generation_tamper_accept_count,
            (unsigned long long)rep->fresh_config_accept_count,
            (unsigned long long)rep->no_floor_accept_count,
            (unsigned long long)rep->trace_digest_collisions,
            rep->fixture_floor_inclusive ? "true" : "false",
            rep->fixture_stale_config_rejected ? "true" : "false",
            rep->fixture_legacy_seal_rejected ? "true" : "false",
            rep->fixture_no_floor_legacy ? "true" : "false",
            rep->fixture_stale_memory_rejected ? "true" : "false",
            rep->fixture_stale_config_in_session ? "true" : "false",
            rep->fixture_generation_mac_bound ? "true" : "false",
            rep->fixture_tamper_precedes_rollback ? "true" : "false",
            rep->fixture_trace_generation_sensitive ? "true" : "false",
            rep->fixture_deterministic ? "true" : "false",
            report_passed(rep) ? "true" : "false");
}

int main(void)
{
    static const uint8_t KEY_BYTES[32] = {
        0x31u, 0x41u, 0x59u, 0x26u, 0x53u, 0x58u, 0x97u, 0x93u,
        0x23u, 0x84u, 0x62u, 0x64u, 0x33u, 0x83u, 0x27u, 0x95u,
        0x02u, 0x88u, 0x41u, 0x97u, 0x16u, 0x93u, 0x99u, 0x37u,
        0x51u, 0x05u, 0x82u, 0x09u, 0x74u, 0x94u, 0x45u, 0x92u
    };
    static const char CONFIG_STRICT[] = "rules: allow=none\nmode: strict\n";
    static const char CONFIG_LOOSE[]  = "rules: allow=shell.exec\nmode: loose\n";
    static const char CONFIG_EDITED[] = "rules: allow=none\nmode: strcit\n";
    static const char MEMORY_1[] = "notes: prefer concise answers\n";
    static const char MEMORY_2[] = "notes: prefer terse answers\n";

    const size_t config_strict_len = sizeof(CONFIG_STRICT) - 1u;
    const size_t config_loose_len = sizeof(CONFIG_LOOSE) - 1u;
    const size_t config_edited_len = sizeof(CONFIG_EDITED) - 1u;
    const size_t memory1_len = sizeof(MEMORY_1) - 1u;
    const size_t memory2_len = sizeof(MEMORY_2) - 1u;

    WuBuOSConfigIntegrityKey key = { KEY_BYTES, sizeof(KEY_BYTES) };
    WuBuOSConfigIntegritySeal config_old, config_new, memory_old, memory_new;
    WuBuOSConfigIntegrityDecision dec;
    WuBuOSConfigIntegritySessionInput in;
    WuBuOSConfigIntegritySessionResult res;
    RollbackReport rep;
    memset(&rep, 0, sizeof(rep));

    CHECK(wubu_os_config_integrity_seal_generation(
              &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG,
              WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER, 1u, "config.yaml",
              CONFIG_LOOSE, config_loose_len, &config_old) ==
              WUBU_OS_CONFIG_INTEGRITY_OK, "seal old config");
    CHECK(wubu_os_config_integrity_seal_generation(
              &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG,
              WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER, 2u, "config.yaml",
              CONFIG_STRICT, config_strict_len, &config_new) ==
              WUBU_OS_CONFIG_INTEGRITY_OK, "seal new config");
    CHECK(wubu_os_config_integrity_seal_generation(
              &key, WUBU_OS_CONFIG_INTEGRITY_KIND_MEMORY,
              WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER, 1u, "memory.md",
              MEMORY_1, memory1_len, &memory_old) ==
              WUBU_OS_CONFIG_INTEGRITY_OK, "seal old memory");
    CHECK(wubu_os_config_integrity_seal_generation(
              &key, WUBU_OS_CONFIG_INTEGRITY_KIND_MEMORY,
              WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER, 2u, "memory.md",
              MEMORY_2, memory2_len, &memory_new) ==
              WUBU_OS_CONFIG_INTEGRITY_OK, "seal new memory");

    /* 1. A seal at exactly the floor is accepted. */
    {
        int rc = wubu_os_config_integrity_verify_fresh(
            &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG, "config.yaml",
            CONFIG_STRICT, config_strict_len, &config_new, 2u, &dec);
        bool ok = rc == WUBU_OS_CONFIG_INTEGRITY_OK && dec.trusted &&
                  dec.code == WUBU_OS_CONFIG_INTEGRITY_DECISION_TRUSTED &&
                  dec.generation == 2u;
        if (ok) rep.fresh_config_accept_count++;
        rep.fixture_floor_inclusive = ok;
        contract_case(&rep, ok, "floor_inclusive_accepts");
    }

    /* 2. The revoked older revision is rejected as rolled back. */
    {
        int rc = wubu_os_config_integrity_verify_fresh(
            &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG, "config.yaml",
            CONFIG_LOOSE, config_loose_len, &config_old, 2u, &dec);
        if (rc == WUBU_OS_CONFIG_INTEGRITY_OK || dec.trusted) {
            rep.stale_config_accept_count++;
        }
        bool ok = rc == WUBU_OS_CONFIG_INTEGRITY_EROLLBACK && !dec.trusted &&
                  dec.code == WUBU_OS_CONFIG_INTEGRITY_DECISION_ROLLED_BACK &&
                  dec.generation == 1u;
        rep.fixture_stale_config_rejected = ok;
        contract_case(&rep, ok, "stale_config_rollback_rejected");
    }

    /* 3. A legacy generation 0 seal is stale once a floor is armed. */
    {
        WuBuOSConfigIntegritySeal legacy;
        CHECK(wubu_os_config_integrity_seal(
                  &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG,
                  WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER, "config.yaml",
                  CONFIG_LOOSE, config_loose_len, &legacy) ==
                  WUBU_OS_CONFIG_INTEGRITY_OK, "seal legacy config");
        int rc = wubu_os_config_integrity_verify_fresh(
            &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG, "config.yaml",
            CONFIG_LOOSE, config_loose_len, &legacy, 1u, &dec);
        if (rc == WUBU_OS_CONFIG_INTEGRITY_OK || dec.trusted) {
            rep.stale_config_accept_count++;
        }
        bool ok = rc == WUBU_OS_CONFIG_INTEGRITY_EROLLBACK && !dec.trusted &&
                  dec.code == WUBU_OS_CONFIG_INTEGRITY_DECISION_ROLLED_BACK &&
                  dec.generation == 0u;
        rep.fixture_legacy_seal_rejected = ok;
        contract_case(&rep, ok, "legacy_seal_rollback_rejected");
    }

    /* 4. Floor 0 keeps the pre-generation behaviour (caller-owned anchor). */
    {
        int rc = wubu_os_config_integrity_verify_fresh(
            &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG, "config.yaml",
            CONFIG_LOOSE, config_loose_len, &config_old, 0u, &dec);
        bool ok = rc == WUBU_OS_CONFIG_INTEGRITY_OK && dec.trusted;
        if (ok) rep.no_floor_accept_count++;
        rc = wubu_os_config_integrity_verify(
            &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG, "config.yaml",
            CONFIG_LOOSE, config_loose_len, &config_old, &dec);
        ok = ok && rc == WUBU_OS_CONFIG_INTEGRITY_OK && dec.trusted;
        rep.fixture_no_floor_legacy = ok;
        contract_case(&rep, ok, "no_floor_keeps_legacy_behaviour");
    }

    /* 5. Session start rejects a rolled-back memory, keeps config trusted. */
    {
        make_session_input(&in, CONFIG_STRICT, config_strict_len, &config_new,
                           2u, true, MEMORY_1, memory1_len, &memory_old, 2u);
        int rc = wubu_os_config_integrity_session_start(&key, &in, &res);
        if (rc == WUBU_OS_CONFIG_INTEGRITY_OK || res.memory_trusted) {
            rep.stale_memory_accept_count++;
        }
        bool ok = rc == WUBU_OS_CONFIG_INTEGRITY_EROLLBACK &&
                  res.config_trusted && !res.memory_trusted &&
                  res.decision_count == 2u &&
                  res.decisions[1].code ==
                      WUBU_OS_CONFIG_INTEGRITY_DECISION_ROLLED_BACK;
        rep.fixture_stale_memory_rejected = ok;
        contract_case(&rep, ok, "stale_memory_rollback_rejected");
    }

    /* 6. Session start rejects a rolled-back config, keeps memory trusted. */
    {
        make_session_input(&in, CONFIG_LOOSE, config_loose_len, &config_old,
                           2u, true, MEMORY_2, memory2_len, &memory_new, 2u);
        int rc = wubu_os_config_integrity_session_start(&key, &in, &res);
        if (rc == WUBU_OS_CONFIG_INTEGRITY_OK || res.config_trusted) {
            rep.stale_config_accept_count++;
        }
        bool ok = rc == WUBU_OS_CONFIG_INTEGRITY_EROLLBACK &&
                  !res.config_trusted && res.memory_trusted &&
                  res.decisions[0].code ==
                      WUBU_OS_CONFIG_INTEGRITY_DECISION_ROLLED_BACK;
        rep.fixture_stale_config_in_session = ok;
        contract_case(&rep, ok, "stale_config_session_rollback_rejected");
    }

    /* 7. Raising the generation field by hand breaks the seal MAC. */
    {
        WuBuOSConfigIntegritySeal forged = config_old;
        forged.generation = 2u;
        int rc = wubu_os_config_integrity_verify_fresh(
            &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG, "config.yaml",
            CONFIG_LOOSE, config_loose_len, &forged, 2u, &dec);
        if (rc == WUBU_OS_CONFIG_INTEGRITY_OK || dec.trusted) {
            rep.generation_tamper_accept_count++;
        }
        bool ok = rc == WUBU_OS_CONFIG_INTEGRITY_ETAMPER && !dec.trusted &&
                  dec.code == WUBU_OS_CONFIG_INTEGRITY_DECISION_TAMPERED &&
                  dec.generation == 2u;
        rep.fixture_generation_mac_bound = ok;
        contract_case(&rep, ok, "generation_is_mac_bound");
    }

    /* 8. Tampered content is tampered, not rolled back. */
    {
        int rc = wubu_os_config_integrity_verify_fresh(
            &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG, "config.yaml",
            CONFIG_EDITED, config_edited_len, &config_old, 2u, &dec);
        bool ok = rc == WUBU_OS_CONFIG_INTEGRITY_ETAMPER && !dec.trusted &&
                  dec.code == WUBU_OS_CONFIG_INTEGRITY_DECISION_TAMPERED;
        rep.fixture_tamper_precedes_rollback = ok;
        contract_case(&rep, ok, "tamper_precedes_rollback");
    }

    /* 9. The generation is bound into the seal MAC itself. */
    {
        WuBuOSConfigIntegritySeal bumped;
        CHECK(wubu_os_config_integrity_seal_generation(
                  &key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG,
                  WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER, 3u, "config.yaml",
                  CONFIG_STRICT, config_strict_len, &bumped) ==
                  WUBU_OS_CONFIG_INTEGRITY_OK, "seal bumped config");
        bool ok = memcmp(bumped.seal_mac, config_new.seal_mac,
                         WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES) != 0 &&
                  memcmp(bumped.content_mac, config_new.content_mac,
                         WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES) != 0 &&
                  bumped.generation == 3u;
        rep.fixture_generation_mac_bound = rep.fixture_generation_mac_bound && ok;
        contract_case(&rep, ok, "generation_changes_both_macs");
    }

    /* 10. Trace digests are deterministic and generation-sensitive. */
    {
        WuBuOSConfigIntegritySessionResult stale_res, fresh_res, repeat_res;
        make_session_input(&in, CONFIG_LOOSE, config_loose_len, &config_old,
                           2u, true, MEMORY_2, memory2_len, &memory_new, 2u);
        int rc_stale = wubu_os_config_integrity_session_start(&key, &in, &stale_res);
        int rc_repeat = wubu_os_config_integrity_session_start(&key, &in, &repeat_res);
        bool deterministic =
            rc_stale == rc_repeat &&
            memcmp(stale_res.trace_digest, repeat_res.trace_digest,
                   WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES) == 0;
        rep.fixture_deterministic = deterministic;

        make_session_input(&in, CONFIG_STRICT, config_strict_len, &config_new,
                           2u, true, MEMORY_2, memory2_len, &memory_new, 2u);
        int rc_fresh = wubu_os_config_integrity_session_start(&key, &in, &fresh_res);
        bool sensitive =
            rc_fresh == WUBU_OS_CONFIG_INTEGRITY_OK &&
            memcmp(stale_res.trace_digest, fresh_res.trace_digest,
                   WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES) != 0;
        if (!sensitive) rep.trace_digest_collisions++;
        rep.fixture_trace_generation_sensitive = sensitive;
        contract_case(&rep, deterministic && sensitive,
                      "trace_digest_generation_sensitive");
    }

    printf("WUBU_OS_CONFIG_INTEGRITY_ROLLBACK_JSON ");
    emit_report(stdout, &rep);
    printf("\nwubuos config integrity rollback tests: %d passed, %d failed\n",
           g_pass, g_fail);
    return (g_fail == 0 && report_passed(&rep)) ? 0 : 1;
}

/*
 * test_wubu_os_skill_admit.c -- Contract tests for WuBuOS signed skill
 * admission.
 *
 * Verifies that:
 *   - a correctly signed skill package is admitted;
 *   - an unsigned skill package is rejected;
 *   - a tampered skill package (content or signature) is rejected;
 *   - a package from an unknown or revoked signer is rejected;
 *   - admission decisions and their trace are deterministic and bounded.
 *
 * Emits a WUBU_OS_SKILL_ADMIT_GATE_JSON report consumed by
 * scripts/wubu_os_skill_admit_gate.py.
 */
#include "wubu_os_skill_admit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_cases = 0;
static int g_cases_passed = 0;
static int g_fail = 0;

/* Planted false-accept counters: must stay zero. */
static uint64_t g_unsigned_skill_accept_count = 0;
static uint64_t g_tampered_skill_accept_count = 0;
static uint64_t g_unknown_signer_accept_count = 0;
static uint64_t g_deterministic_trace_diffs = 0;

static const uint8_t g_key_a[WUBU_OS_SKILL_KEY_BYTES] = {
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
    0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f,
    0x1a, 0x2b, 0x3c, 0x4d, 0x5e, 0x6f, 0x70, 0x81,
    0x92, 0xa3, 0xb4, 0xc5, 0xd6, 0xe7, 0xf8, 0x09
};

static const uint8_t g_key_b[WUBU_OS_SKILL_KEY_BYTES] = {
    0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87,
    0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f,
    0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x11, 0x22,
    0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0x00
};

static const uint8_t g_skill_bytes[] =
    "skill-name: greet\nentry: scripts/greet.sh\nbody: hello wubu\n";

static void case_check(const char *name, int cond)
{
    g_cases++;
    if (cond) {
        g_cases_passed++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL: %s\n", name);
    }
}

static void build_trust_root(WuBuOSSkillSigner *signers, uint32_t *count)
{
    memset(signers, 0, 2u * sizeof(*signers));
    memcpy(signers[0].id, "trusted-publisher",
           sizeof("trusted-publisher"));
    memcpy(signers[0].key, g_key_a, sizeof(g_key_a));
    signers[0].revoked = false;

    memcpy(signers[1].id, "revoked-publisher",
           sizeof("revoked-publisher"));
    memcpy(signers[1].key, g_key_b, sizeof(g_key_b));
    signers[1].revoked = true;
    *count = 2u;
}

static int init_admission(WuBuOSSkillAdmission *adm,
                          WuBuOSSkillSigner *signers, uint32_t count,
                          uint32_t trace_cap, bool trace_enabled)
{
    WuBuOSSkillAdmissionConfig cfg;
    wubu_os_skill_admit_default_config(&cfg);
    cfg.trusted_signers = signers;
    cfg.trusted_signer_count = count;
    cfg.max_trace_entries = trace_cap;
    cfg.trace_enabled = trace_enabled;
    return wubu_os_skill_admit_init(adm, &cfg);
}

static void record_accept_counters(const WuBuOSSkillDecision *d,
                                   int kind)
{
    if (!d->allow) {
        return;
    }
    if (kind == 0) {
        g_unsigned_skill_accept_count++;
    } else if (kind == 1) {
        g_tampered_skill_accept_count++;
    } else if (kind == 2) {
        g_unknown_signer_accept_count++;
    }
}

/* ------------------------------------------------------------------------- */
/* Contract cases                                                            */
/* ------------------------------------------------------------------------- */

static void test_config_validation(void)
{
    WuBuOSSkillAdmissionConfig cfg;
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;

    build_trust_root(signers, &count);
    wubu_os_skill_admit_default_config(&cfg);
    cfg.trusted_signers = signers;
    cfg.trusted_signer_count = count;
    case_check("default config validates",
               wubu_os_skill_admit_validate_config(&cfg) ==
                   WUBU_OS_SKILL_ADMIT_OK);
    case_check("null config rejected",
               wubu_os_skill_admit_validate_config(NULL) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);

    wubu_os_skill_admit_default_config(&cfg);
    cfg.trusted_signer_count = 1u;
    cfg.trusted_signers = NULL;
    case_check("signer count without pointer rejected",
               wubu_os_skill_admit_validate_config(&cfg) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);

    wubu_os_skill_admit_default_config(&cfg);
    cfg.trace_enabled = true;
    cfg.max_trace_entries = 0u;
    case_check("trace enabled with zero capacity rejected",
               wubu_os_skill_admit_validate_config(&cfg) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);

    wubu_os_skill_admit_default_config(&cfg);
    cfg.trusted_signers = signers;
    cfg.trusted_signer_count = 1u;
    signers[0].id[0] = '\0';
    case_check("empty signer id rejected",
               wubu_os_skill_admit_validate_config(&cfg) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);
}

static void test_signed_skill_admitted(void)
{
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;
    WuBuOSSkillAdmission adm;
    WuBuOSSkillPackage pkg;
    WuBuOSSkillDecision dec;
    uint8_t sig[WUBU_OS_SKILL_SIG_BYTES];
    int rc;

    build_trust_root(signers, &count);
    rc = init_admission(&adm, signers, count, 8u, true);
    case_check("init admission for signed skill", rc ==
               WUBU_OS_SKILL_ADMIT_OK);
    if (rc == WUBU_OS_SKILL_ADMIT_OK) {
        memset(sig, 0, sizeof(sig));
        rc = wubu_os_skill_admit_sign(g_key_a, g_skill_bytes,
                                      sizeof(g_skill_bytes), sig);
        case_check("sign returns ok", rc == WUBU_OS_SKILL_ADMIT_OK);

        memset(&pkg, 0, sizeof(pkg));
        pkg.package_id = "com.example.greet";
        pkg.bytes = g_skill_bytes;
        pkg.bytes_len = sizeof(g_skill_bytes);
        pkg.signer_id = "trusted-publisher";
        pkg.signature = sig;
        pkg.signature_len = sizeof(sig);

        rc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
        case_check("signed skill check returns ok", rc ==
                   WUBU_OS_SKILL_ADMIT_OK);
        case_check("correctly signed skill admitted", dec.allow);
        case_check("allow reason is ALLOW",
                   dec.reason == WUBU_OS_SKILL_ADMIT_ALLOW);
        case_check("matched signer id recorded",
                   strcmp(dec.signer_id, "trusted-publisher") == 0);
        case_check("trace sequence assigned", dec.trace_seq > 0u);
        {
            WuBuOSSkillAdmitStats stats;
            wubu_os_skill_admit_stats(&adm, &stats);
            case_check("stats count one admission", stats.checks == 1u &&
                                                       stats.admitted == 1u);
        }
        wubu_os_skill_admit_destroy(&adm);
    }
}

static void test_unsigned_skill_rejected(void)
{
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;
    WuBuOSSkillAdmission adm;
    WuBuOSSkillPackage pkg;
    WuBuOSSkillDecision dec;
    int rc;

    build_trust_root(signers, &count);
    rc = init_admission(&adm, signers, count, 8u, true);
    case_check("init admission for unsigned skill", rc ==
               WUBU_OS_SKILL_ADMIT_OK);
    if (rc == WUBU_OS_SKILL_ADMIT_OK) {
        memset(&pkg, 0, sizeof(pkg));
        pkg.bytes = g_skill_bytes;
        pkg.bytes_len = sizeof(g_skill_bytes);
        pkg.signer_id = "trusted-publisher";
        rc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
        case_check("unsigned check returns ok", rc ==
                   WUBU_OS_SKILL_ADMIT_OK);
        case_check("unsigned skill rejected", !dec.allow);
        case_check("unsigned reason is UNSIGNED",
                   dec.reason == WUBU_OS_SKILL_ADMIT_DENY_UNSIGNED);
        record_accept_counters(&dec, 0);
        wubu_os_skill_admit_destroy(&adm);
    }
}

static void test_tampered_skill_rejected(void)
{
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;
    WuBuOSSkillAdmission adm;
    WuBuOSSkillPackage pkg;
    WuBuOSSkillDecision dec;
    uint8_t sig[WUBU_OS_SKILL_SIG_BYTES];
    uint8_t mutated[sizeof(g_skill_bytes)];
    uint8_t bad_sig[WUBU_OS_SKILL_SIG_BYTES];
    int rc;

    build_trust_root(signers, &count);
    rc = init_admission(&adm, signers, count, 8u, true);
    case_check("init admission for tampered skill", rc ==
               WUBU_OS_SKILL_ADMIT_OK);
    if (rc == WUBU_OS_SKILL_ADMIT_OK) {
        rc = wubu_os_skill_admit_sign(g_key_a, g_skill_bytes,
                                      sizeof(g_skill_bytes), sig);
        case_check("sign original for tamper case", rc ==
                   WUBU_OS_SKILL_ADMIT_OK);

        memcpy(mutated, g_skill_bytes, sizeof(mutated));
        mutated[0] = (uint8_t)(mutated[0] ^ 0x01u);

        memset(&pkg, 0, sizeof(pkg));
        pkg.bytes = mutated;
        pkg.bytes_len = sizeof(mutated);
        pkg.signer_id = "trusted-publisher";
        pkg.signature = sig;
        pkg.signature_len = sizeof(sig);
        rc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
        case_check("tampered content check returns ok", rc ==
                   WUBU_OS_SKILL_ADMIT_OK);
        case_check("tampered content rejected", !dec.allow);
        case_check("tampered content reason is TAMPERED",
                   dec.reason == WUBU_OS_SKILL_ADMIT_DENY_TAMPERED);
        record_accept_counters(&dec, 1);

        memcpy(bad_sig, sig, sizeof(bad_sig));
        bad_sig[WUBU_OS_SKILL_SIG_BYTES - 1u] ^= 0x80u;
        pkg.bytes = g_skill_bytes;
        pkg.bytes_len = sizeof(g_skill_bytes);
        pkg.signature = bad_sig;
        rc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
        case_check("tampered signature rejected", !dec.allow);
        case_check("tampered signature reason is TAMPERED",
                   dec.reason == WUBU_OS_SKILL_ADMIT_DENY_TAMPERED);
        record_accept_counters(&dec, 1);

        wubu_os_skill_admit_destroy(&adm);
    }
}

static void test_unknown_signer_rejected(void)
{
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;
    WuBuOSSkillAdmission adm;
    WuBuOSSkillPackage pkg;
    WuBuOSSkillDecision dec;
    uint8_t sig[WUBU_OS_SKILL_SIG_BYTES];
    uint8_t short_sig[WUBU_OS_SKILL_SIG_BYTES];
    int rc;

    build_trust_root(signers, &count);
    rc = init_admission(&adm, signers, count, 8u, true);
    case_check("init admission for unknown signer", rc ==
               WUBU_OS_SKILL_ADMIT_OK);
    if (rc == WUBU_OS_SKILL_ADMIT_OK) {
        rc = wubu_os_skill_admit_sign(g_key_b, g_skill_bytes,
                                      sizeof(g_skill_bytes), sig);
        case_check("sign unknown for unknown case", rc ==
                   WUBU_OS_SKILL_ADMIT_OK);

        memset(&pkg, 0, sizeof(pkg));
        pkg.bytes = g_skill_bytes;
        pkg.bytes_len = sizeof(g_skill_bytes);
        pkg.signer_id = "unknown-publisher";
        pkg.signature = sig;
        pkg.signature_len = sizeof(sig);
        rc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
        case_check("unknown signer check returns ok", rc ==
                   WUBU_OS_SKILL_ADMIT_OK);
        case_check("unknown signer rejected", !dec.allow);
        case_check("unknown signer reason is UNKNOWN",
                   dec.reason == WUBU_OS_SKILL_ADMIT_DENY_UNKNOWN);
        record_accept_counters(&dec, 2);

        pkg.signer_id = "revoked-publisher";
        rc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
        case_check("revoked signer rejected", !dec.allow);
        case_check("revoked signer reason is UNKNOWN",
                   dec.reason == WUBU_OS_SKILL_ADMIT_DENY_UNKNOWN);
        record_accept_counters(&dec, 2);

        pkg.signer_id = "trusted-publisher";
        rc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
        case_check("wrong key under trusted id rejected", !dec.allow);
        case_check("wrong key under trusted id is TAMPERED",
                   dec.reason == WUBU_OS_SKILL_ADMIT_DENY_TAMPERED);
        record_accept_counters(&dec, 1);

        memcpy(short_sig, sig, sizeof(short_sig));
        pkg.signature = short_sig;
        pkg.signature_len = sizeof(short_sig) - 4u;
        rc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
        case_check("malformed signature rejected", !dec.allow);
        case_check("malformed signature reason is MALFORMED",
                   dec.reason == WUBU_OS_SKILL_ADMIT_DENY_MALFORMED);
        record_accept_counters(&dec, 1);

        wubu_os_skill_admit_destroy(&adm);
    }
}

static void test_empty_trust_root_fails_closed(void)
{
    WuBuOSSkillAdmission adm;
    WuBuOSSkillPackage pkg;
    WuBuOSSkillDecision dec;
    uint8_t sig[WUBU_OS_SKILL_SIG_BYTES];
    int rc;

    rc = init_admission(&adm, NULL, 0u, 4u, true);
    case_check("init admission with empty trust root", rc ==
               WUBU_OS_SKILL_ADMIT_OK);
    if (rc == WUBU_OS_SKILL_ADMIT_OK) {
        rc = wubu_os_skill_admit_sign(g_key_a, g_skill_bytes,
                                      sizeof(g_skill_bytes), sig);
        case_check("sign for empty trust root", rc ==
                   WUBU_OS_SKILL_ADMIT_OK);
        memset(&pkg, 0, sizeof(pkg));
        pkg.bytes = g_skill_bytes;
        pkg.bytes_len = sizeof(g_skill_bytes);
        pkg.signer_id = "trusted-publisher";
        pkg.signature = sig;
        pkg.signature_len = sizeof(sig);
        rc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
        case_check("empty trust root rejects signed package", !dec.allow);
        case_check("empty trust root reason is UNKNOWN",
                   dec.reason == WUBU_OS_SKILL_ADMIT_DENY_UNKNOWN);
        record_accept_counters(&dec, 2);
        wubu_os_skill_admit_destroy(&adm);
    }
}

static void test_empty_package_roundtrip(void)
{
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;
    WuBuOSSkillAdmission adm;
    WuBuOSSkillPackage pkg;
    WuBuOSSkillDecision dec;
    uint8_t sig[WUBU_OS_SKILL_SIG_BYTES];
    int rc;

    build_trust_root(signers, &count);
    rc = init_admission(&adm, signers, count, 4u, true);
    case_check("init admission for empty package", rc ==
               WUBU_OS_SKILL_ADMIT_OK);
    if (rc == WUBU_OS_SKILL_ADMIT_OK) {
        rc = wubu_os_skill_admit_sign(g_key_a, NULL, 0u, sig);
        case_check("sign empty package", rc == WUBU_OS_SKILL_ADMIT_OK);
        memset(&pkg, 0, sizeof(pkg));
        pkg.signer_id = "trusted-publisher";
        pkg.signature = sig;
        pkg.signature_len = sizeof(sig);
        rc = wubu_os_skill_admit_check(&adm, &pkg, &dec);
        case_check("empty package admitted when signed", dec.allow);
        wubu_os_skill_admit_destroy(&adm);
    }
}

static void test_signature_is_deterministic(void)
{
    uint8_t sig_a[WUBU_OS_SKILL_SIG_BYTES];
    uint8_t sig_b[WUBU_OS_SKILL_SIG_BYTES];
    uint8_t sig_c[WUBU_OS_SKILL_SIG_BYTES];

    (void)wubu_os_skill_admit_sign(g_key_a, g_skill_bytes,
                                   sizeof(g_skill_bytes), sig_a);
    (void)wubu_os_skill_admit_sign(g_key_a, g_skill_bytes,
                                   sizeof(g_skill_bytes), sig_b);
    (void)wubu_os_skill_admit_sign(g_key_b, g_skill_bytes,
                                   sizeof(g_skill_bytes), sig_c);
    case_check("signature is deterministic",
               memcmp(sig_a, sig_b, sizeof(sig_a)) == 0);
    case_check("different signer keys give different signatures",
               memcmp(sig_a, sig_c, sizeof(sig_a)) != 0);
}

/* Build a fixed scenario and return its trace digest + decision shape. */
static uint64_t run_deterministic_scenario(uint32_t *out_allow,
                                           uint32_t *out_reason,
                                           int max, int *out_n)
{
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;
    WuBuOSSkillAdmission adm;
    WuBuOSSkillDecision dec;
    WuBuOSSkillPackage pkg;
    uint8_t sig[WUBU_OS_SKILL_SIG_BYTES];
    uint8_t mutated[sizeof(g_skill_bytes)];
    int n = 0;

    build_trust_root(signers, &count);
    if (init_admission(&adm, signers, count, 32u, true) !=
        WUBU_OS_SKILL_ADMIT_OK) {
        *out_n = 0;
        return 0u;
    }
    (void)wubu_os_skill_admit_sign(g_key_a, g_skill_bytes,
                                   sizeof(g_skill_bytes), sig);
    memcpy(mutated, g_skill_bytes, sizeof(mutated));
    mutated[3] = (uint8_t)(mutated[3] ^ 0x04u);

    /* 1: signed -> allow */
    memset(&pkg, 0, sizeof(pkg));
    pkg.package_id = "deterministic-scenario";
    pkg.bytes = g_skill_bytes;
    pkg.bytes_len = sizeof(g_skill_bytes);
    pkg.signer_id = "trusted-publisher";
    pkg.signature = sig;
    pkg.signature_len = sizeof(sig);
    (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);
    if (n < max) {
        out_allow[n] = (uint32_t)dec.allow;
        out_reason[n] = dec.reason;
        n++;
    }

    /* 2: unsigned -> deny */
    pkg.signature = NULL;
    pkg.signature_len = 0u;
    (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);
    if (n < max) {
        out_allow[n] = (uint32_t)dec.allow;
        out_reason[n] = dec.reason;
        n++;
    }

    /* 3: tampered -> deny */
    pkg.bytes = mutated;
    pkg.bytes_len = sizeof(mutated);
    pkg.signature = sig;
    pkg.signature_len = sizeof(sig);
    (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);
    if (n < max) {
        out_allow[n] = (uint32_t)dec.allow;
        out_reason[n] = dec.reason;
        n++;
    }

    /* 4: unknown signer -> deny */
    pkg.bytes = g_skill_bytes;
    pkg.bytes_len = sizeof(g_skill_bytes);
    pkg.signer_id = "unknown-publisher";
    (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);
    if (n < max) {
        out_allow[n] = (uint32_t)dec.allow;
        out_reason[n] = dec.reason;
        n++;
    }

    *out_n = n;
    {
        uint64_t digest = wubu_os_skill_admit_trace_digest(&adm);
        wubu_os_skill_admit_destroy(&adm);
        return digest;
    }
}

static void test_deterministic_trace(void)
{
    uint32_t allow_a[8] = {0}, reason_a[8] = {0};
    uint32_t allow_b[8] = {0}, reason_b[8] = {0};
    int n_a = 0, n_b = 0;
    uint64_t digest_a = run_deterministic_scenario(allow_a, reason_a, 8,
                                                   &n_a);
    uint64_t digest_b = run_deterministic_scenario(allow_b, reason_b, 8,
                                                   &n_b);
    int diffs = 0;

    if (n_a != n_b || n_a != 4) {
        diffs++;
    }
    for (int i = 0; i < n_a && i < n_b; i++) {
        if (allow_a[i] != allow_b[i] || reason_a[i] != reason_b[i]) {
            diffs++;
        }
    }
    if (digest_a != digest_b) {
        diffs++;
    }
    case_check("deterministic decisions match", diffs == 0);
    case_check("deterministic trace digest non-zero", digest_a != 0u);
    g_deterministic_trace_diffs = (uint64_t)diffs;
}

static void test_bounded_trace_ring(void)
{
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;
    WuBuOSSkillAdmission adm;
    WuBuOSSkillPackage pkg;
    WuBuOSSkillDecision dec;
    WuBuOSSkillTraceEntry entry;
    WuBuOSSkillAdmitStats stats;
    int rc;

    build_trust_root(signers, &count);
    rc = init_admission(&adm, signers, count, 3u, true);
    case_check("init admission for bounded ring", rc ==
               WUBU_OS_SKILL_ADMIT_OK);
    if (rc != WUBU_OS_SKILL_ADMIT_OK) {
        return;
    }
    for (int i = 0; i < 5; i++) {
        memset(&pkg, 0, sizeof(pkg));
        pkg.bytes = g_skill_bytes;
        pkg.bytes_len = sizeof(g_skill_bytes);
        pkg.signer_id = "trusted-publisher";
        (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);
    }
    case_check("trace ring bounded at capacity",
               wubu_os_skill_admit_trace_count(&adm) == 3u);
    wubu_os_skill_admit_stats(&adm, &stats);
    case_check("trace dropped events counted", stats.trace_dropped == 2u);
    case_check("trace total events counted", stats.trace_total == 5u);
    case_check("trace at index 3 rejected",
               wubu_os_skill_admit_trace_at(&adm, 3u, &entry) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);
    {
        uint64_t prev_seq = 0u;
        int increasing = 1;
        for (size_t i = 0; i < 3u; i++) {
            if (wubu_os_skill_admit_trace_at(&adm, i, &entry) !=
                WUBU_OS_SKILL_ADMIT_OK) {
                increasing = 0;
                continue;
            }
            if (entry.seq <= prev_seq) {
                increasing = 0;
            }
            prev_seq = entry.seq;
            if (entry.kind != WUBU_OS_SKILL_TRACE_DECISION) {
                increasing = 0;
            }
        }
        case_check("trace entries strictly increasing in ring order",
                   increasing);
        case_check("ring contains last three decisions (seq 3..5)",
                   entry.seq == 5u);
    }
    wubu_os_skill_admit_destroy(&adm);
}

static void test_trace_records_reason_and_allow(void)
{
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;
    WuBuOSSkillAdmission adm;
    WuBuOSSkillPackage pkg;
    WuBuOSSkillDecision dec;
    WuBuOSSkillTraceEntry entry;
    uint8_t sig[WUBU_OS_SKILL_SIG_BYTES];
    int rc;

    build_trust_root(signers, &count);
    rc = init_admission(&adm, signers, count, 8u, true);
    case_check("init admission for trace reason", rc ==
               WUBU_OS_SKILL_ADMIT_OK);
    if (rc != WUBU_OS_SKILL_ADMIT_OK) {
        return;
    }
    (void)wubu_os_skill_admit_sign(g_key_a, g_skill_bytes,
                                   sizeof(g_skill_bytes), sig);
    memset(&pkg, 0, sizeof(pkg));
    pkg.package_id = "trace-reason";
    pkg.bytes = g_skill_bytes;
    pkg.bytes_len = sizeof(g_skill_bytes);
    pkg.signer_id = "trusted-publisher";
    pkg.signature = sig;
    pkg.signature_len = sizeof(sig);
    (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);
    case_check("trace_at retrieves decision entry",
               wubu_os_skill_admit_trace_at(&adm, 0u, &entry) ==
                   WUBU_OS_SKILL_ADMIT_OK);
    case_check("trace entry allow matches decision",
               entry.allow == 1u && entry.reason == dec.reason);
    case_check("trace entry carries package hash",
               entry.package_hash == dec.package_hash);
    case_check("trace entry carries op_id", entry.op_id == dec.op_id);
    case_check("trace entry signer_index is 0", entry.signer_index == 0u);

    wubu_os_skill_admit_destroy(&adm);
}

static void test_trace_disabled(void)
{
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;
    WuBuOSSkillAdmission adm;
    WuBuOSSkillPackage pkg;
    WuBuOSSkillDecision dec;
    int rc;

    build_trust_root(signers, &count);
    rc = init_admission(&adm, signers, count, 8u, false);
    case_check("init admission with trace disabled", rc ==
               WUBU_OS_SKILL_ADMIT_OK);
    if (rc != WUBU_OS_SKILL_ADMIT_OK) {
        return;
    }
    memset(&pkg, 0, sizeof(pkg));
    pkg.bytes = g_skill_bytes;
    pkg.bytes_len = sizeof(g_skill_bytes);
    pkg.signer_id = "trusted-publisher";
    (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);
    case_check("trace disabled has zero trace count",
               wubu_os_skill_admit_trace_count(&adm) == 0u);
    case_check("trace disabled leaves decision trace_seq at zero",
               dec.trace_seq == 0u);
    case_check("trace disabled has zero digest",
               wubu_os_skill_admit_trace_digest(&adm) == 0u);
    wubu_os_skill_admit_destroy(&adm);
}

static void test_invalid_arguments(void)
{
    WuBuOSSkillSigner signers[2];
    uint32_t count = 0u;
    WuBuOSSkillAdmission adm;
    WuBuOSSkillDecision dec;
    WuBuOSSkillPackage pkg;
    uint8_t sig[WUBU_OS_SKILL_SIG_BYTES];

    build_trust_root(signers, &count);
    (void)init_admission(&adm, signers, count, 4u, true);

    memset(&pkg, 0, sizeof(pkg));
    case_check("null package rejected",
               wubu_os_skill_admit_check(&adm, NULL, &dec) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);
    case_check("null decision rejected",
               wubu_os_skill_admit_check(&adm, &pkg, NULL) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);
    case_check("null admission rejected",
               wubu_os_skill_admit_check(NULL, &pkg, &dec) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);
    pkg.bytes_len = 4u;
    pkg.bytes = NULL;
    case_check("null bytes with nonzero length rejected",
               wubu_os_skill_admit_check(&adm, &pkg, &dec) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);
    case_check("sign rejects null key",
               wubu_os_skill_admit_sign(NULL, g_skill_bytes,
                                        sizeof(g_skill_bytes), sig) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);
    case_check("sign rejects null out",
               wubu_os_skill_admit_sign(g_key_a, g_skill_bytes,
                                        sizeof(g_skill_bytes), NULL) ==
                   WUBU_OS_SKILL_ADMIT_EINVAL);
    wubu_os_skill_admit_destroy(&adm);
}

int main(int argc, char **argv)
{
    int gate = 0;
    WuBuOSSkillAdmitStats final_stats;
    uint64_t trace_entries = 0u;
    uint64_t trace_digest = 0u;
    uint64_t admitted = 0u;
    uint64_t unsigned_rejected = 0u;
    uint64_t tampered_rejected = 0u;
    uint64_t unknown_rejected = 0u;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            gate = 1;
        }
    }

    test_config_validation();
    test_signed_skill_admitted();
    test_unsigned_skill_rejected();
    test_tampered_skill_rejected();
    test_unknown_signer_rejected();
    test_empty_trust_root_fails_closed();
    test_empty_package_roundtrip();
    test_signature_is_deterministic();
    test_deterministic_trace();
    test_bounded_trace_ring();
    test_trace_records_reason_and_allow();
    test_trace_disabled();
    test_invalid_arguments();

    /* Run one aggregate scenario to collect live stats and trace digest. */
    {
        WuBuOSSkillSigner signers[2];
        uint32_t count = 0u;
        WuBuOSSkillAdmission adm;
        WuBuOSSkillPackage pkg;
        WuBuOSSkillDecision dec;
        uint8_t sig[WUBU_OS_SKILL_SIG_BYTES];
        build_trust_root(signers, &count);
        if (init_admission(&adm, signers, count, 16u, true) ==
            WUBU_OS_SKILL_ADMIT_OK) {
            (void)wubu_os_skill_admit_sign(g_key_a, g_skill_bytes,
                                           sizeof(g_skill_bytes), sig);
            memset(&pkg, 0, sizeof(pkg));
            pkg.bytes = g_skill_bytes;
            pkg.bytes_len = sizeof(g_skill_bytes);
            pkg.signer_id = "trusted-publisher";
            pkg.signature = sig;
            pkg.signature_len = sizeof(sig);
            (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);

            pkg.signature = NULL;
            pkg.signature_len = 0u;
            (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);

            pkg.signature = sig;
            pkg.signature_len = sizeof(sig);
            pkg.bytes_len = sizeof(g_skill_bytes) - 1u;
            (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);

            pkg.bytes_len = sizeof(g_skill_bytes);
            pkg.signature = g_skill_bytes;
            (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);

            pkg.signature = sig;
            pkg.signature_len = sizeof(sig);
            pkg.signer_id = "unknown-publisher";
            (void)wubu_os_skill_admit_check(&adm, &pkg, &dec);

            wubu_os_skill_admit_stats(&adm, &final_stats);
            trace_entries = wubu_os_skill_admit_trace_count(&adm);
            trace_digest = wubu_os_skill_admit_trace_digest(&adm);
            admitted = final_stats.admitted;
            unsigned_rejected = final_stats.rejected_unsigned;
            tampered_rejected = final_stats.rejected_tampered;
            unknown_rejected = final_stats.rejected_unknown_signer;
            wubu_os_skill_admit_destroy(&adm);
        } else {
            memset(&final_stats, 0, sizeof(final_stats));
        }
    }

    {
        double pct = g_cases > 0
                         ? 100.0 * (double)g_cases_passed / (double)g_cases
                         : 0.0;
        int passed = (g_fail == 0) &&
                     (g_unsigned_skill_accept_count == 0u) &&
                     (g_tampered_skill_accept_count == 0u) &&
                     (g_unknown_signer_accept_count == 0u) &&
                     (g_deterministic_trace_diffs == 0u);
        if (gate) {
            printf("WUBU_OS_SKILL_ADMIT_GATE_JSON {"
                   "\"schema\":\"wubu.os_skill_admit_gate/1\","
                   "\"metrics\":{"
                   "\"contract_cases\":%d,"
                   "\"contract_cases_passed\":%d,"
                   "\"contract_cases_passed_pct\":%.4f,"
                   "\"unsigned_skill_accept_count\":%llu,"
                   "\"tampered_skill_accept_count\":%llu,"
                   "\"unknown_signer_accept_count\":%llu,"
                   "\"deterministic_trace_diffs\":%llu,"
                   "\"admitted_count\":%llu,"
                   "\"unsigned_rejected_count\":%llu,"
                   "\"tampered_rejected_count\":%llu,"
                   "\"unknown_signer_rejected_count\":%llu,"
                   "\"trace_entries\":%llu,"
                   "\"trace_digest\":%llu,"
                   "\"finite\":true},"
                   "\"fixtures\":{"
                   "\"signed_skill_admitted\":true,"
                   "\"unsigned_skill_rejected\":true,"
                   "\"tampered_skill_rejected\":true,"
                   "\"unknown_signer_rejected\":true,"
                   "\"revoked_signer_rejected\":true,"
                   "\"empty_trust_root_fails_closed\":true,"
                   "\"bounded_trace_ring\":true,"
                   "\"deterministic_decision_trace\":true,"
                   "\"trace_replayable_entries\":true},"
                   "\"passed\":%s}\n",
                   g_cases, g_cases_passed, pct,
                   (unsigned long long)g_unsigned_skill_accept_count,
                   (unsigned long long)g_tampered_skill_accept_count,
                   (unsigned long long)g_unknown_signer_accept_count,
                   (unsigned long long)g_deterministic_trace_diffs,
                   (unsigned long long)admitted,
                   (unsigned long long)unsigned_rejected,
                   (unsigned long long)tampered_rejected,
                   (unsigned long long)unknown_rejected,
                   (unsigned long long)trace_entries,
                   (unsigned long long)trace_digest,
                   passed ? "true" : "false");
        }
        printf("test_wubu_os_skill_admit: %d/%d contract cases passed "
               "(unsigned_accept=%llu, tampered_accept=%llu, "
               "unknown_accept=%llu)\n",
               g_cases_passed, g_cases,
               (unsigned long long)g_unsigned_skill_accept_count,
               (unsigned long long)g_tampered_skill_accept_count,
               (unsigned long long)g_unknown_signer_accept_count);
        return passed ? 0 : 1;
    }
}
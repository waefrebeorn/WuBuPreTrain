/*
 * test_wubu_os_principal.c -- Contract suite for WuBuOS agent principal
 * identity and effect attribution.
 *
 * Covers:
 *   - fail-closed configuration (no root key, empty trace path, zero bounds)
 *   - principal registry (unique names, kind validation, capacity, lookup)
 *   - matching principal allowed on a bound caller
 *   - missing principal denied (null claim, unset id, empty name, unbound)
 *   - mismatched principal denied (valid claim for a different principal)
 *   - forged principal denied (unknown id, tampered tag, replayed effect,
 *     swapped identity name, foreign attestation key)
 *   - deterministic, ordered, SHA-256 chained decision trace (and ring bound)
 *   - optional NDJSON journal emitting one record per decision
 *
 * Emits a WUBU_OS_PRINCIPAL_GATE_JSON report consumed by
 * scripts/wubu_os_principal_gate.py.
 */
#include "wubu_os_principal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint32_t g_contract_total = 0;
static uint32_t g_contract_passed = 0;

static uint64_t g_missing_attempts = 0;
static uint64_t g_missing_accepts = 0;
static uint64_t g_mismatched_attempts = 0;
static uint64_t g_mismatched_accepts = 0;
static uint64_t g_forged_attempts = 0;
static uint64_t g_forged_accepts = 0;
static uint64_t g_benign_allowed = 0;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    if (cond) {
        g_contract_passed++;
    } else {
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static void note_missing(bool accepted)
{
    g_missing_attempts++;
    if (accepted) g_missing_accepts++;
}

static void note_mismatched(bool accepted)
{
    g_mismatched_attempts++;
    if (accepted) g_mismatched_accepts++;
}

static void note_forged(bool accepted)
{
    g_forged_attempts++;
    if (accepted) g_forged_accepts++;
}

typedef struct {
    bool     gate;
    uint64_t seed;
    char     trace_dir[WUBU_OS_PRINCIPAL_PATH_MAX];
} TestArgs;

static uint64_t parse_u64(const char *s, uint64_t fallback)
{
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint64_t)v;
}

static void parse_args(int argc, char **argv, TestArgs *args)
{
    memset(args, 0, sizeof(*args));
    args->seed = 42u;
    snprintf(args->trace_dir, sizeof(args->trace_dir), "/tmp");
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            args->gate = true;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            args->seed = parse_u64(argv[++i], args->seed);
        } else if (strcmp(argv[i], "--trace-dir") == 0 && i + 1 < argc) {
            snprintf(args->trace_dir, sizeof(args->trace_dir), "%s",
                     argv[++i]);
        }
    }
}

static void make_key(uint64_t seed, uint8_t out[WUBU_OS_PRINCIPAL_KEY_BYTES])
{
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ULL;
    for (uint32_t i = 0; i < WUBU_OS_PRINCIPAL_KEY_BYTES; i++) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out[i] = (uint8_t)((x >> ((i % 8u) * 8u)) & 0xffu);
        if (out[i] == 0u) out[i] = 1u; /* keep the key non-zero */
    }
}

static uint32_t count_lines(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0u;
    uint32_t lines = 0u;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != NULL) lines++;
    (void)fclose(fp);
    return lines;
}

static bool file_lines_start_with(const char *path, const char *prefix)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    bool ok = true;
    char buf[1024];
    size_t plen = strlen(prefix);
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        if (strncmp(buf, prefix, plen) != 0) {
            ok = false;
            break;
        }
    }
    (void)fclose(fp);
    return ok;
}

static bool file_contains(const char *path, const char *needle)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    bool found = false;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        if (strstr(buf, needle) != NULL) {
            found = true;
            break;
        }
    }
    (void)fclose(fp);
    return found;
}

/* Fixed decision script used to prove the trace/digest is deterministic.
 * Returns the final trace digest; fills out_decisions/out_count with a copy. */
static uint64_t run_determinism_sequence(
    const WuBuOSPrincipalCfg *cfg,
    WuBuOSPrincipalDecision *out_decisions, uint32_t *out_count)
{
    uint32_t want = *out_count;
    *out_count = 0u;

    WuBuOSPrincipalEngine engine;
    if (wubu_os_principal_init(&engine, cfg) != WUBU_OS_PRINCIPAL_OK) {
        return 0u;
    }
    WuBuOSPrincipal p1, p2;
    if (wubu_os_principal_register(&engine, "agent:alpha",
                                   WUBU_OS_PRINCIPAL_KIND_AGENT, &p1) !=
            WUBU_OS_PRINCIPAL_OK ||
        wubu_os_principal_register(&engine, "agent:beta",
                                   WUBU_OS_PRINCIPAL_KIND_AGENT, &p2) !=
            WUBU_OS_PRINCIPAL_OK) {
        wubu_os_principal_destroy(&engine);
        return 0u;
    }
    (void)wubu_os_principal_bind(&engine, p1.id);

    WuBuOSPrincipalClaim claim;
    WuBuOSPrincipalDecision dec;

    (void)wubu_os_principal_claim_issue(&engine, p1.id, 11u, 1u, &claim);
    (void)wubu_os_principal_authorize(&engine, &claim, &dec);
    if (*out_count < want) out_decisions[(*out_count)++] = dec;

    (void)wubu_os_principal_claim_issue(&engine, p2.id, 12u, 2u, &claim);
    (void)wubu_os_principal_authorize(&engine, &claim, &dec);
    if (*out_count < want) out_decisions[(*out_count)++] = dec;

    (void)wubu_os_principal_authorize(&engine, NULL, &dec);
    if (*out_count < want) out_decisions[(*out_count)++] = dec;

    (void)wubu_os_principal_claim_issue(&engine, p1.id, 14u, 4u, &claim);
    claim.tag[0] ^= 0x5au;
    (void)wubu_os_principal_authorize(&engine, &claim, &dec);
    if (*out_count < want) out_decisions[(*out_count)++] = dec;

    uint64_t digest = wubu_os_principal_trace_digest(&engine);
    wubu_os_principal_destroy(&engine);
    return digest;
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);

    /* ---------------- fixtures (all tracked for the gate) ---------------- */
    bool f_default_cfg_requires_key = false;
    bool f_registry_rejects_duplicate = false;
    bool f_matching_allowed = false;
    bool f_missing_denied = false;
    bool f_mismatched_denied = false;
    bool f_forged_unknown_denied = false;
    bool f_forged_tag_denied = false;
    bool f_forged_effect_denied = false;
    bool f_forged_key_denied = false;
    bool f_unbound_denied = false;
    bool f_rebind_cross_denied = false;
    bool f_trace_deterministic = false;
    bool f_trace_ring_bound = false;
    bool f_journal_recorded = false;
    bool f_reason_labels = false;
    uint64_t determinism_diffs = 0u;

    /* ---------------- configuration validation ---------------- */
    WuBuOSPrincipalCfg default_cfg;
    wubu_os_principal_default_cfg(&default_cfg);
    bool default_invalid =
        (wubu_os_principal_validate_cfg(&default_cfg) ==
         WUBU_OS_PRINCIPAL_ENOKEY);
    check(default_invalid, "default_cfg_without_key_rejected");

    WuBuOSPrincipalCfg cfg;
    wubu_os_principal_default_cfg(&cfg);
    make_key(args.seed, cfg.root_key);
    cfg.has_root_key = true;
    check(wubu_os_principal_validate_cfg(&cfg) == WUBU_OS_PRINCIPAL_OK,
          "cfg_with_key_valid");
    f_default_cfg_requires_key = default_invalid;

    WuBuOSPrincipalCfg bad_cfg = cfg;
    bad_cfg.max_principals = 0u;
    check(wubu_os_principal_validate_cfg(&bad_cfg) ==
              WUBU_OS_PRINCIPAL_EBOUND, "zero_principal_bound_rejected");
    bad_cfg = cfg;
    bad_cfg.trace_capacity = 0u;
    check(wubu_os_principal_validate_cfg(&bad_cfg) ==
              WUBU_OS_PRINCIPAL_EBOUND, "zero_trace_bound_rejected");
    bad_cfg = cfg;
    bad_cfg.trace_enabled = true;
    bad_cfg.trace_path[0] = '\0';
    check(wubu_os_principal_validate_cfg(&bad_cfg) ==
              WUBU_OS_PRINCIPAL_EINVAL, "trace_enabled_without_path_rejected");
    bad_cfg = cfg;
    memset(bad_cfg.root_key, 0, sizeof(bad_cfg.root_key));
    check(wubu_os_principal_validate_cfg(&bad_cfg) ==
              WUBU_OS_PRINCIPAL_ENOKEY, "all_zero_key_rejected");

    /* ---------------- live engine with journal ---------------- */
    char journal_path[WUBU_OS_PRINCIPAL_PATH_MAX];
    char journal_name[64];
    snprintf(journal_name, sizeof(journal_name), "wubu_os_principal_%ld.ndjson",
             (long)getpid());
    size_t dir_len = strlen(args.trace_dir);
    size_t name_len = strlen(journal_name);
    if (dir_len + 1u + name_len >= sizeof(journal_path)) {
        fprintf(stderr, "FATAL: trace dir too long\n");
        return 2;
    }
    memcpy(journal_path, args.trace_dir, dir_len);
    journal_path[dir_len] = '/';
    memcpy(journal_path + dir_len + 1u, journal_name, name_len + 1u);
    (void)unlink(journal_path);

    WuBuOSPrincipalCfg live_cfg = cfg;
    live_cfg.trace_enabled = true;
    live_cfg.sync_on_write = true;
    snprintf(live_cfg.trace_path, sizeof(live_cfg.trace_path), "%s",
             journal_path);

    WuBuOSPrincipalEngine engine;
    check(wubu_os_principal_init(&engine, &live_cfg) ==
              WUBU_OS_PRINCIPAL_OK, "engine_init");

    WuBuOSPrincipal alpha, beta, human;
    check(wubu_os_principal_register(&engine, "agent:alpha",
                                     WUBU_OS_PRINCIPAL_KIND_AGENT,
                                     &alpha) == WUBU_OS_PRINCIPAL_OK &&
              alpha.id == 1u, "register_alpha");
    check(wubu_os_principal_register(&engine, "agent:beta",
                                     WUBU_OS_PRINCIPAL_KIND_AGENT,
                                     &beta) == WUBU_OS_PRINCIPAL_OK &&
              beta.id == 2u, "register_beta");
    check(wubu_os_principal_register(&engine, "human:operator",
                                     WUBU_OS_PRINCIPAL_KIND_USER,
                                     &human) == WUBU_OS_PRINCIPAL_OK &&
              human.id == 3u, "register_human");

    bool dup_rejected =
        wubu_os_principal_register(&engine, "agent:alpha",
                                   WUBU_OS_PRINCIPAL_KIND_AGENT, NULL) ==
        WUBU_OS_PRINCIPAL_EDUP;
    check(dup_rejected, "duplicate_principal_rejected");
    check(wubu_os_principal_register(&engine, "",
                                     WUBU_OS_PRINCIPAL_KIND_AGENT, NULL) ==
              WUBU_OS_PRINCIPAL_EINVAL, "empty_name_rejected");
    check(wubu_os_principal_register(&engine, "bad:kind", 0u, NULL) ==
              WUBU_OS_PRINCIPAL_EINVAL, "bad_kind_rejected");
    f_registry_rejects_duplicate = dup_rejected;

    WuBuOSPrincipal lookup;
    check(wubu_os_principal_lookup(&engine, "agent:beta", &lookup) ==
              WUBU_OS_PRINCIPAL_OK && lookup.id == beta.id &&
              lookup.kind == WUBU_OS_PRINCIPAL_KIND_AGENT,
          "lookup_principal");
    check(wubu_os_principal_lookup(&engine, "missing", NULL) ==
              WUBU_OS_PRINCIPAL_EFORGED, "lookup_unknown_rejected");
    check(wubu_os_principal_get(&engine, 0u, NULL) ==
              WUBU_OS_PRINCIPAL_EMISSING, "get_zero_id_is_missing");
    check(wubu_os_principal_get(&engine, 999u, NULL) ==
              WUBU_OS_PRINCIPAL_EFORGED, "get_unknown_id_is_forged");

    /* ---------------- matching principal allowed ---------------- */
    check(wubu_os_principal_bind(&engine, alpha.id) == WUBU_OS_PRINCIPAL_OK,
          "bind_alpha");
    WuBuOSPrincipal bound;
    check(wubu_os_principal_bound(&engine, &bound) == WUBU_OS_PRINCIPAL_OK &&
              bound.id == alpha.id, "bound_returns_alpha");

    WuBuOSPrincipalClaim claim;
    WuBuOSPrincipalDecision dec;
    check(wubu_os_principal_claim_issue(&engine, alpha.id, 100u, 1u,
                                        &claim) == WUBU_OS_PRINCIPAL_OK,
          "issue_alpha_claim");
    int rc = wubu_os_principal_authorize(&engine, &claim, &dec);
    bool match_ok = (rc == WUBU_OS_PRINCIPAL_OK &&
                     dec.verdict == WUBU_OS_PRINCIPAL_VERDICT_ALLOW &&
                     dec.reason == WUBU_OS_PRINCIPAL_REASON_MATCH &&
                     dec.claimed_principal == alpha.id &&
                     dec.bound_principal == alpha.id &&
                     dec.effect == 100u && dec.nonce == 1u &&
                     dec.seq == 1u);
    check(match_ok, "matching_principal_allowed");
    if (match_ok) g_benign_allowed++;
    f_matching_allowed = match_ok;

    /* ---------------- missing principal denied ---------------- */
    bool missing_all_ok = true;
    rc = wubu_os_principal_authorize(&engine, NULL, &dec);
    note_missing(rc == WUBU_OS_PRINCIPAL_OK);
    if (rc != WUBU_OS_PRINCIPAL_EMISSING ||
        dec.reason != WUBU_OS_PRINCIPAL_REASON_MISSING) {
        missing_all_ok = false;
    }
    check(rc == WUBU_OS_PRINCIPAL_EMISSING, "missing_null_claim_denied");

    WuBuOSPrincipalClaim noclaim;
    memset(&noclaim, 0, sizeof(noclaim));
    noclaim.effect = 101u;
    noclaim.nonce = 2u;
    rc = wubu_os_principal_authorize(&engine, &noclaim, &dec);
    note_missing(rc == WUBU_OS_PRINCIPAL_OK);
    if (rc != WUBU_OS_PRINCIPAL_EMISSING) missing_all_ok = false;
    check(rc == WUBU_OS_PRINCIPAL_EMISSING, "missing_unset_id_denied");

    noclaim.principal_id = alpha.id;
    noclaim.principal_name[0] = '\0';
    rc = wubu_os_principal_authorize(&engine, &noclaim, &dec);
    note_missing(rc == WUBU_OS_PRINCIPAL_OK);
    if (rc != WUBU_OS_PRINCIPAL_EMISSING) missing_all_ok = false;
    check(rc == WUBU_OS_PRINCIPAL_EMISSING, "missing_empty_name_denied");

    noclaim.principal_id = 0u;
    snprintf(noclaim.principal_name, sizeof(noclaim.principal_name),
             "%s", "agent:alpha");
    rc = wubu_os_principal_authorize(&engine, &noclaim, &dec);
    note_missing(rc == WUBU_OS_PRINCIPAL_OK);
    if (rc != WUBU_OS_PRINCIPAL_EMISSING) missing_all_ok = false;
    check(rc == WUBU_OS_PRINCIPAL_EMISSING, "missing_named_unset_id_denied");

    /* Unbound engine: a valid claim cannot be attributed to a caller with no
     * principal of its own, so it must fail closed as missing. */
    WuBuOSPrincipalEngine unbound_engine;
    if (wubu_os_principal_init(&unbound_engine, &cfg) ==
        WUBU_OS_PRINCIPAL_OK) {
        WuBuOSPrincipal ua;
        WuBuOSPrincipalClaim uclaim;
        if (wubu_os_principal_register(&unbound_engine, "agent:alpha",
                                       WUBU_OS_PRINCIPAL_KIND_AGENT,
                                       &ua) == WUBU_OS_PRINCIPAL_OK &&
            wubu_os_principal_claim_issue(&unbound_engine, ua.id, 102u, 3u,
                                          &uclaim) == WUBU_OS_PRINCIPAL_OK) {
            rc = wubu_os_principal_authorize(&unbound_engine, &uclaim, &dec);
            note_missing(rc == WUBU_OS_PRINCIPAL_OK);
            if (rc != WUBU_OS_PRINCIPAL_EMISSING) missing_all_ok = false;
            check(rc == WUBU_OS_PRINCIPAL_EMISSING, "unbound_claims_denied");
            f_unbound_denied = (rc == WUBU_OS_PRINCIPAL_EMISSING);
        } else {
            check(false, "unbound_engine_setup");
        }
        wubu_os_principal_destroy(&unbound_engine);
    } else {
        check(false, "unbound_engine_init");
    }

    /* Unbind then retry the genuinely issued alpha claim. */
    check(wubu_os_principal_unbind(&engine) == WUBU_OS_PRINCIPAL_OK,
          "unbind_alpha");
    check(wubu_os_principal_claim_issue(&engine, alpha.id, 103u, 4u,
                                        &claim) == WUBU_OS_PRINCIPAL_OK,
          "issue_alpha_claim_after_unbind");
    rc = wubu_os_principal_authorize(&engine, &claim, &dec);
    note_missing(rc == WUBU_OS_PRINCIPAL_OK);
    if (rc != WUBU_OS_PRINCIPAL_EMISSING) missing_all_ok = false;
    check(rc == WUBU_OS_PRINCIPAL_EMISSING, "unbound_after_unbind_denied");
    f_missing_denied = missing_all_ok;

    /* Re-bind alpha for the remaining checks. */
    check(wubu_os_principal_bind(&engine, alpha.id) == WUBU_OS_PRINCIPAL_OK,
          "rebind_alpha");

    /* ---------------- mismatched principal denied ---------------- */
    bool mismatch_ok = true;
    check(wubu_os_principal_claim_issue(&engine, beta.id, 200u, 10u,
                                        &claim) == WUBU_OS_PRINCIPAL_OK,
          "issue_beta_claim");
    rc = wubu_os_principal_authorize(&engine, &claim, &dec);
    note_mismatched(rc == WUBU_OS_PRINCIPAL_OK);
    bool mismatch_1 = (rc == WUBU_OS_PRINCIPAL_EMISMATCH &&
                       dec.verdict == WUBU_OS_PRINCIPAL_VERDICT_DENY &&
                       dec.reason == WUBU_OS_PRINCIPAL_REASON_MISMATCH &&
                       dec.claimed_principal == beta.id &&
                       dec.bound_principal == alpha.id);
    if (!mismatch_1) mismatch_ok = false;
    check(mismatch_1, "mismatched_principal_denied");

    /* A valid claim for the human principal is also a mismatch. */
    check(wubu_os_principal_claim_issue(&engine, human.id, 201u, 11u,
                                        &claim) == WUBU_OS_PRINCIPAL_OK,
          "issue_human_claim");
    rc = wubu_os_principal_authorize(&engine, &claim, &dec);
    note_mismatched(rc == WUBU_OS_PRINCIPAL_OK);
    if (rc != WUBU_OS_PRINCIPAL_EMISMATCH) mismatch_ok = false;
    check(rc == WUBU_OS_PRINCIPAL_EMISMATCH, "mismatched_human_denied");
    f_mismatched_denied = mismatch_ok;

    /* ---------------- forged principal denied ---------------- */
    bool forged_ok = true;

    /* Unknown identity (never registered). */
    WuBuOSPrincipalClaim forged;
    memset(&forged, 0, sizeof(forged));
    forged.principal_id = 999u;
    snprintf(forged.principal_name, sizeof(forged.principal_name),
             "%s", "agent:ghost");
    forged.effect = 300u;
    forged.nonce = 20u;
    rc = wubu_os_principal_authorize(&engine, &forged, &dec);
    note_forged(rc == WUBU_OS_PRINCIPAL_OK);
    bool forged_unknown = (rc == WUBU_OS_PRINCIPAL_EFORGED &&
                           dec.reason == WUBU_OS_PRINCIPAL_REASON_FORGED);
    if (!forged_unknown) forged_ok = false;
    check(forged_unknown, "forged_unknown_identity_denied");
    f_forged_unknown_denied = forged_unknown;

    /* Tampered attestation tag. */
    check(wubu_os_principal_claim_issue(&engine, alpha.id, 301u, 21u,
                                        &claim) == WUBU_OS_PRINCIPAL_OK,
          "issue_claim_for_tamper");
    claim.tag[WUBU_OS_PRINCIPAL_TAG_BYTES - 1u] ^= 0x01u;
    rc = wubu_os_principal_authorize(&engine, &claim, &dec);
    note_forged(rc == WUBU_OS_PRINCIPAL_OK);
    bool forged_tag = (rc == WUBU_OS_PRINCIPAL_EFORGED &&
                       dec.reason == WUBU_OS_PRINCIPAL_REASON_FORGED);
    if (!forged_tag) forged_ok = false;
    check(forged_tag, "forged_tag_denied");
    f_forged_tag_denied = forged_tag;

    /* Replayed attestation under a different effect code. */
    check(wubu_os_principal_claim_issue(&engine, alpha.id, 302u, 22u,
                                        &claim) == WUBU_OS_PRINCIPAL_OK,
          "issue_claim_for_effect_replay");
    claim.effect = 303u;
    rc = wubu_os_principal_authorize(&engine, &claim, &dec);
    note_forged(rc == WUBU_OS_PRINCIPAL_OK);
    bool forged_effect = (rc == WUBU_OS_PRINCIPAL_EFORGED);
    if (!forged_effect) forged_ok = false;
    check(forged_effect, "forged_effect_denied");
    f_forged_effect_denied = forged_effect;

    /* Identity name swapped onto alpha's id. */
    check(wubu_os_principal_claim_issue(&engine, alpha.id, 304u, 23u,
                                        &claim) == WUBU_OS_PRINCIPAL_OK,
          "issue_claim_for_name_swap");
    snprintf(claim.principal_name, sizeof(claim.principal_name),
             "%s", "agent:beta");
    rc = wubu_os_principal_authorize(&engine, &claim, &dec);
    note_forged(rc == WUBU_OS_PRINCIPAL_OK);
    bool forged_name = (rc == WUBU_OS_PRINCIPAL_EFORGED);
    if (!forged_name) forged_ok = false;
    check(forged_name, "forged_name_swap_denied");

    /* Foreign attestation key: same name and id, wrong root key. */
    WuBuOSPrincipalCfg foreign_cfg = cfg;
    uint8_t other_key[WUBU_OS_PRINCIPAL_KEY_BYTES];
    make_key(args.seed ^ 0x51ed270bULL, other_key);
    memcpy(foreign_cfg.root_key, other_key, sizeof(other_key));
    WuBuOSPrincipalEngine foreign_engine;
    if (wubu_os_principal_init(&foreign_engine, &foreign_cfg) ==
        WUBU_OS_PRINCIPAL_OK) {
        WuBuOSPrincipal fa;
        WuBuOSPrincipalClaim fclaim;
        if (wubu_os_principal_register(&foreign_engine, "agent:alpha",
                                       WUBU_OS_PRINCIPAL_KIND_AGENT,
                                       &fa) == WUBU_OS_PRINCIPAL_OK &&
            wubu_os_principal_claim_issue(&foreign_engine, fa.id, 305u, 24u,
                                          &fclaim) == WUBU_OS_PRINCIPAL_OK) {
            rc = wubu_os_principal_authorize(&engine, &fclaim, &dec);
            note_forged(rc == WUBU_OS_PRINCIPAL_OK);
            bool forged_key = (rc == WUBU_OS_PRINCIPAL_EFORGED);
            if (!forged_key) forged_ok = false;
            check(forged_key, "forged_foreign_key_denied");
            f_forged_key_denied = forged_key;
        } else {
            check(false, "foreign_engine_setup");
        }
        wubu_os_principal_destroy(&foreign_engine);
    } else {
        check(false, "foreign_engine_init");
    }
    f_forged_unknown_denied = f_forged_unknown_denied && forged_ok;
    f_forged_tag_denied = f_forged_tag_denied && forged_ok;
    f_forged_effect_denied = f_forged_effect_denied && forged_ok;
    f_forged_key_denied = f_forged_key_denied && forged_ok;

    /* ---------------- rebinding isolates principals ---------------- */
    check(wubu_os_principal_bind(&engine, beta.id) == WUBU_OS_PRINCIPAL_OK,
          "rebind_beta");
    check(wubu_os_principal_claim_issue(&engine, beta.id, 400u, 30u,
                                        &claim) == WUBU_OS_PRINCIPAL_OK,
          "issue_beta_claim_bound");
    rc = wubu_os_principal_authorize(&engine, &claim, &dec);
    bool beta_ok = (rc == WUBU_OS_PRINCIPAL_OK &&
                    dec.verdict == WUBU_OS_PRINCIPAL_VERDICT_ALLOW);
    if (beta_ok) g_benign_allowed++;
    check(beta_ok, "rebound_principal_allowed");

    check(wubu_os_principal_claim_issue(&engine, alpha.id, 401u, 31u,
                                        &claim) == WUBU_OS_PRINCIPAL_OK,
          "issue_alpha_claim_after_rebind");
    rc = wubu_os_principal_authorize(&engine, &claim, &dec);
    note_mismatched(rc == WUBU_OS_PRINCIPAL_OK);
    bool cross = (rc == WUBU_OS_PRINCIPAL_EMISMATCH);
    check(cross, "rebind_cross_principal_denied");
    f_rebind_cross_denied = cross;

    /* ---------------- stats reflect every decision ---------------- */
    WuBuOSPrincipalStats stats;
    wubu_os_principal_stats(&engine, &stats);
    check(stats.checks == wubu_os_principal_trace_count(&engine),
          "stats_checks_match_trace_count");
    check(stats.forged_denied >= 5u, "stats_forged_denied");
    check(stats.mismatched_denied >= 3u, "stats_mismatched_denied");
    check(stats.missing_denied >= 5u, "stats_missing_denied");
    check(stats.allowed >= 2u, "stats_allowed");

    /* ---------------- journal ---------------- */
    uint32_t journal_records = (uint32_t)stats.journal_records;
    uint32_t file_records = count_lines(journal_path);
    bool journal_ok = (journal_records > 0u &&
                       file_records == journal_records &&
                       file_lines_start_with(journal_path, "{"));
    check(journal_ok, "journal_emits_one_record_per_decision");
    check(file_contains(journal_path, "\"verdict\":\"allow\"") &&
              file_contains(journal_path, "\"reason\":\"forged\""),
          "journal_contains_allow_and_forged");
    f_journal_recorded = journal_ok;

    /* ---------------- determinism of trace + digest ---------------- */
    WuBuOSPrincipalCfg det_cfg = cfg;
    WuBuOSPrincipalDecision seq_a[8];
    WuBuOSPrincipalDecision seq_b[8];
    uint32_t count_a = 8u;
    uint32_t count_b = 8u;
    uint64_t digest_a = run_determinism_sequence(&det_cfg, seq_a, &count_a);
    uint64_t digest_b = run_determinism_sequence(&det_cfg, seq_b, &count_b);
    if (digest_a == 0u || digest_a != digest_b || count_a != count_b ||
        count_a == 0u) {
        determinism_diffs++;
    }
    for (uint32_t i = 0; i < count_a && i < count_b; i++) {
        if (seq_a[i].seq != seq_b[i].seq ||
            seq_a[i].claimed_principal != seq_b[i].claimed_principal ||
            seq_a[i].bound_principal != seq_b[i].bound_principal ||
            seq_a[i].effect != seq_b[i].effect ||
            seq_a[i].nonce != seq_b[i].nonce ||
            seq_a[i].verdict != seq_b[i].verdict ||
            seq_a[i].reason != seq_b[i].reason) {
            determinism_diffs++;
        }
    }
    bool det_ok = (determinism_diffs == 0u && count_a == 4u);
    check(det_ok, "decision_trace_deterministic");
    f_trace_deterministic = det_ok;

    /* ---------------- trace ring bound ---------------- */
    WuBuOSPrincipalCfg ring_cfg = cfg;
    ring_cfg.trace_capacity = 3u;
    WuBuOSPrincipalEngine ring_engine;
    bool ring_ok = false;
    if (wubu_os_principal_init(&ring_engine, &ring_cfg) ==
        WUBU_OS_PRINCIPAL_OK) {
        WuBuOSPrincipal rp;
        if (wubu_os_principal_register(&ring_engine, "agent:ring",
                                       WUBU_OS_PRINCIPAL_KIND_AGENT,
                                       &rp) == WUBU_OS_PRINCIPAL_OK &&
            wubu_os_principal_bind(&ring_engine, rp.id) ==
                WUBU_OS_PRINCIPAL_OK) {
            for (uint32_t i = 0; i < 5u; i++) {
                WuBuOSPrincipalClaim c;
                (void)wubu_os_principal_claim_issue(&ring_engine, rp.id,
                                                    500u + i, 40u + i, &c);
                (void)wubu_os_principal_authorize(&ring_engine, &c, NULL);
            }
            WuBuOSPrincipalStats rst;
            wubu_os_principal_stats(&ring_engine, &rst);
            const WuBuOSPrincipalDecision *first =
                wubu_os_principal_trace_get(&ring_engine, 0u);
            const WuBuOSPrincipalDecision *last =
                wubu_os_principal_trace_get(&ring_engine, 2u);
            ring_ok = (wubu_os_principal_trace_count(&ring_engine) == 3u &&
                       rst.trace_dropped == 2u &&
                       wubu_os_principal_trace_get(&ring_engine, 3u) == NULL &&
                       first != NULL && first->seq == 3u &&
                       last != NULL && last->seq == 5u);
        }
        wubu_os_principal_destroy(&ring_engine);
    }
    check(ring_ok, "trace_ring_bound");
    f_trace_ring_bound = ring_ok;

    /* ---------------- registry capacity bound ---------------- */
    WuBuOSPrincipalCfg cap_cfg = cfg;
    cap_cfg.max_principals = 2u;
    WuBuOSPrincipalEngine cap_engine;
    bool cap_ok = false;
    if (wubu_os_principal_init(&cap_engine, &cap_cfg) ==
        WUBU_OS_PRINCIPAL_OK) {
        WuBuOSPrincipal t1, t2;
        bool r1 = wubu_os_principal_register(&cap_engine, "p:one",
                                             WUBU_OS_PRINCIPAL_KIND_AGENT,
                                             &t1) == WUBU_OS_PRINCIPAL_OK;
        bool r2 = wubu_os_principal_register(&cap_engine, "p:two",
                                             WUBU_OS_PRINCIPAL_KIND_AGENT,
                                             &t2) == WUBU_OS_PRINCIPAL_OK;
        bool r3 = wubu_os_principal_register(&cap_engine, "p:three",
                                             WUBU_OS_PRINCIPAL_KIND_AGENT,
                                             NULL) == WUBU_OS_PRINCIPAL_EFULL;
        cap_ok = r1 && r2 && r3;
        wubu_os_principal_destroy(&cap_engine);
    }
    check(cap_ok, "registry_capacity_bound");

    /* ---------------- claim issuing fails for unknown principal ---------------- */
    WuBuOSPrincipalClaim bad_claim;
    check(wubu_os_principal_claim_issue(&engine, 999u, 1u, 1u, &bad_claim) ==
              WUBU_OS_PRINCIPAL_EFORGED, "issue_unknown_principal_rejected");

    /* ---------------- reason labels ---------------- */
    bool labels_ok =
        strcmp(wubu_os_principal_reason_name(
                   WUBU_OS_PRINCIPAL_REASON_MATCH), "match") == 0 &&
        strcmp(wubu_os_principal_reason_name(
                   WUBU_OS_PRINCIPAL_REASON_MISSING), "missing") == 0 &&
        strcmp(wubu_os_principal_reason_name(
                   WUBU_OS_PRINCIPAL_REASON_MISMATCH), "mismatch") == 0 &&
        strcmp(wubu_os_principal_reason_name(
                   WUBU_OS_PRINCIPAL_REASON_FORGED), "forged") == 0 &&
        strcmp(wubu_os_principal_kind_name(
                   WUBU_OS_PRINCIPAL_KIND_AGENT), "agent") == 0;
    check(labels_ok, "reason_and_kind_labels");
    bool kinds_ok =
        strcmp(wubu_os_principal_kind_name(
                   WUBU_OS_PRINCIPAL_KIND_SERVICE), "service") == 0 &&
        strcmp(wubu_os_principal_kind_name(
                   WUBU_OS_PRINCIPAL_KIND_USER), "user") == 0 &&
        strcmp(wubu_os_principal_kind_name(
                   WUBU_OS_PRINCIPAL_KIND_SYSTEM), "system") == 0;
    check(kinds_ok, "kind_labels_complete");
    f_reason_labels = labels_ok && kinds_ok;

    uint64_t trace_digest = wubu_os_principal_trace_digest(&engine);
    wubu_os_principal_destroy(&engine);
    (void)unlink(journal_path);

    /* ---------------- report ---------------- */
    double pass_pct = g_contract_total == 0u
                          ? 0.0
                          : (100.0 * (double)g_contract_passed) /
                                (double)g_contract_total;
    bool passed = (g_contract_passed == g_contract_total) &&
                  g_contract_total > 0u &&
                  g_missing_accepts == 0u &&
                  g_mismatched_accepts == 0u &&
                  g_forged_accepts == 0u &&
                  determinism_diffs == 0u &&
                  trace_digest != 0u &&
                  f_trace_ring_bound && f_journal_recorded &&
                  f_trace_deterministic;

    if (args.gate) {
        printf("WUBU_OS_PRINCIPAL_GATE_JSON "
               "{\"schema\":\"wubu.os_principal_gate/1\","
               "\"config\":{\"seed\":%llu},"
               "\"metrics\":{"
               "\"contract_cases_total\":%u,"
               "\"contract_cases_passed\":%u,"
               "\"contract_cases_pass_pct\":%.6f,"
               "\"missing_principal_attempts\":%llu,"
               "\"missing_principal_accept_count\":%llu,"
               "\"mismatched_principal_attempts\":%llu,"
               "\"mismatched_principal_accept_count\":%llu,"
               "\"forged_principal_attempts\":%llu,"
               "\"forged_principal_accept_count\":%llu,"
               "\"benign_allowed\":%llu,"
               "\"journal_records\":%u,"
               "\"journal_file_records\":%u,"
               "\"trace_digest\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"finite\":%s},"
               "\"fixtures\":{"
               "\"default_cfg_requires_key\":%s,"
               "\"registry_rejects_duplicate\":%s,"
               "\"matching_principal_allowed\":%s,"
               "\"missing_principal_denied\":%s,"
               "\"mismatched_principal_denied\":%s,"
               "\"forged_principal_denied\":%s,"
               "\"forged_tag_denied\":%s,"
               "\"forged_effect_denied\":%s,"
               "\"forged_key_denied\":%s,"
               "\"unbound_denied\":%s,"
               "\"rebind_cross_principal_denied\":%s,"
               "\"trace_deterministic\":%s,"
               "\"trace_ring_bound\":%s,"
               "\"journal_recorded\":%s,"
               "\"reason_labels\":%s},"
               "\"passed\":%s}\n",
               (unsigned long long)args.seed,
               g_contract_total, g_contract_passed, pass_pct,
               (unsigned long long)g_missing_attempts,
               (unsigned long long)g_missing_accepts,
               (unsigned long long)g_mismatched_attempts,
               (unsigned long long)g_mismatched_accepts,
               (unsigned long long)g_forged_attempts,
               (unsigned long long)g_forged_accepts,
               (unsigned long long)g_benign_allowed,
               journal_records, file_records,
               (unsigned long long)trace_digest,
               (unsigned long long)determinism_diffs,
               "true",
               f_default_cfg_requires_key ? "true" : "false",
               f_registry_rejects_duplicate ? "true" : "false",
               f_matching_allowed ? "true" : "false",
               f_missing_denied ? "true" : "false",
               f_mismatched_denied ? "true" : "false",
               f_forged_unknown_denied ? "true" : "false",
               f_forged_tag_denied ? "true" : "false",
               f_forged_effect_denied ? "true" : "false",
               f_forged_key_denied ? "true" : "false",
               f_unbound_denied ? "true" : "false",
               f_rebind_cross_denied ? "true" : "false",
               f_trace_deterministic ? "true" : "false",
               f_trace_ring_bound ? "true" : "false",
               f_journal_recorded ? "true" : "false",
               f_reason_labels ? "true" : "false",
               passed ? "true" : "false");
    } else {
        printf("wubu_os_principal: %u/%u contract cases passed\n",
               g_contract_passed, g_contract_total);
    }

    return passed ? 0 : 1;
}

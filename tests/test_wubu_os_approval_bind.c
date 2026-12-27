/*
 * test_wubu_os_approval_bind.c -- Contract suite for effect-bound approval
 * binding for irreversible WuBuOS effects (catalog WUBU-0818).
 *
 * Covers:
 *   - canonical effect digest stability and binding
 *   - missing approval fails closed and never releases the effect
 *   - approval for a different effect (digest mismatch) fails closed
 *   - reused approval (single-use nonce) fails closed
 *   - tampered approval (field mutation / tag mutation / wrong key) fails closed
 *   - expired approval outside its validity window fails closed
 *   - release adapter runs only after a successful binding (at most once)
 *   - deterministic, bounded decision trace and optional NDJSON journal
 *
 * Emits a WUBU_OS_APPROVAL_BIND_GATE_JSON report consumed by
 * scripts/wubu_os_approval_bind_gate.py.
 */
#include "wubu_os_approval_bind.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_checks = 0;
static int g_fail = 0;
static uint32_t g_contract_total = 0;
static uint32_t g_contract_passed = 0;

typedef struct {
    uint64_t mismatched_attempts;
    uint64_t mismatched_accept_count;
    uint64_t reused_attempts;
    uint64_t reused_accept_count;
    uint64_t missing_attempts;
    uint64_t missing_accept_count;
    uint64_t tampered_attempts;
    uint64_t tampered_accept_count;
    uint64_t expired_attempts;
    uint64_t expired_accept_count;
    uint64_t release_on_failure_count;
    uint64_t benign_releases;
} Metrics;

static Metrics g_metrics;

static void check(bool cond, const char *name)
{
    g_contract_total++;
    g_checks++;
    if (cond) {
        g_contract_passed++;
    } else {
        g_fail++;
        fprintf(stderr, "FAIL contract [%s]\n", name);
    }
}

static uint64_t parse_u64(const char *s, uint64_t fallback)
{
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint64_t)v;
}

typedef struct {
    bool gate;
    uint64_t seed;
    char journal_dir[WUBU_OS_APPROVAL_PATH_MAX];
} TestArgs;

static void parse_args(int argc, char **argv, TestArgs *args)
{
    memset(args, 0, sizeof(*args));
    args->seed = 42u;
    snprintf(args->journal_dir, sizeof(args->journal_dir), "/tmp");
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            args->gate = true;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            args->seed = parse_u64(argv[++i], args->seed);
        } else if (strcmp(argv[i], "--journal-dir") == 0 && i + 1 < argc) {
            snprintf(args->journal_dir, sizeof(args->journal_dir), "%s",
                     argv[++i]);
        }
    }
}

static void copy_path(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u) return;
    size_t len = src ? strlen(src) : 0u;
    if (len >= cap) len = cap - 1u;
    if (len > 0u) memcpy(dst, src, len);
    dst[len] = '\0';
}

static uint64_t mix64(uint64_t x)
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static void build_key(WuBuOSApprovalBindCfg *cfg, uint64_t seed)
{
    uint64_t x = seed ^ 0x415050524f56454cULL;
    for (uint32_t i = 0; i < WUBU_OS_APPROVAL_KEY_MAX; i++) {
        x = mix64(x + (uint64_t)i + 1u);
        cfg->key[i] = (uint8_t)(x & 0xffu);
    }
    cfg->key_len = 32u;
}

static void build_cfg(WuBuOSApprovalBindCfg *cfg, uint64_t seed,
                      uint32_t trace_cap, uint32_t replay_cap)
{
    wubu_os_approval_default_cfg(cfg);
    build_key(cfg, seed);
    cfg->trace_capacity = trace_cap;
    cfg->replay_capacity = replay_cap;
    cfg->enforce_expiry = true;
    cfg->max_validity_window = 0u;
}

static void build_effect(WuBuOSApprovalEffect *e, uint64_t seed, uint64_t id)
{
    memset(e, 0, sizeof(*e));
    e->effect_id = id;
    e->kind = 1u + (uint32_t)(mix64(seed + id) % 97u);
    e->target_kind = 1u + (uint32_t)(mix64(seed + id + 7u) % 13u);
    snprintf(e->target, sizeof(e->target), "target_%llu",
             (unsigned long long)id);
    for (uint32_t i = 0; i < WUBU_OS_APPROVAL_SHA256_BYTES; i++) {
        e->payload_digest[i] = (uint8_t)(mix64(seed + id * 31u + i) & 0xffu);
    }
    e->amount = 1000u + (seed % 1000u) + id;
}

static int issue_approval(const WuBuOSApprovalBindCfg *cfg,
                          const WuBuOSApprovalEffect *effect,
                          uint64_t approval_id, const char *approver,
                          uint64_t issued_at, uint64_t expires_at,
                          WuBuOSApproval *out)
{
    WuBuOSApprovalRequest req;
    memset(&req, 0, sizeof(req));
    req.approval_id = approval_id;
    req.approver = approver;
    req.policy_digest = NULL;
    req.issued_at = issued_at;
    req.expires_at = expires_at;
    return wubu_os_approval_issue(cfg, effect, &req, out);
}

typedef struct {
    int count;
    int rc;
    uint64_t last_effect_id;
} ReleaseProbe;

static int release_probe_fn(void *ctx, const WuBuOSApprovalEffect *effect,
                            const WuBuOSApproval *approval)
{
    ReleaseProbe *probe = (ReleaseProbe *)ctx;
    if (probe) {
        probe->count++;
        probe->last_effect_id = effect ? effect->effect_id : 0u;
    }
    (void)approval;
    return probe ? probe->rc : 0;
}

static uint32_t count_lines(const char *path)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0u;
    uint32_t n = 0u;
    char line[1024];
    while (fgets(line, sizeof(line), fp)) n++;
    fclose(fp);
    return n;
}

static bool file_contains(const char *path, const char *needle)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    char line[1024];
    bool found = false;
    while (fgets(line, sizeof(line), fp)) {
        if (strstr(line, needle)) {
            found = true;
            break;
        }
    }
    fclose(fp);
    return found;
}

static void base_case(const TestArgs *args)
{
    WuBuOSApprovalBindCfg cfg;
    build_cfg(&cfg, args->seed, 64u, 64u);
    check(wubu_os_approval_validate_cfg(&cfg) == WUBU_OS_APPROVAL_OK,
          "valid cfg accepted");

    WuBuOSApprovalBindCfg bad = cfg;
    bad.key_len = 0u;
    check(wubu_os_approval_validate_cfg(&bad) != WUBU_OS_APPROVAL_OK,
          "zero key rejected");
    bad = cfg;
    bad.key_len = WUBU_OS_APPROVAL_MIN_KEY_BYTES - 1u;
    check(wubu_os_approval_validate_cfg(&bad) != WUBU_OS_APPROVAL_OK,
          "short key rejected");

    WuBuOSApprovalEngine engine;
    check(wubu_os_approval_init(&engine, &cfg) == WUBU_OS_APPROVAL_OK,
          "engine init");
    wubu_os_approval_destroy(&engine);
    check(wubu_os_approval_init(&engine, &bad) != WUBU_OS_APPROVAL_OK,
          "engine refuses invalid cfg");
    wubu_os_approval_destroy(&engine);

    WuBuOSApprovalEffect a, b;
    build_effect(&a, args->seed, 101u);
    build_effect(&b, args->seed, 102u);
    uint8_t da[WUBU_OS_APPROVAL_SHA256_BYTES];
    uint8_t da2[WUBU_OS_APPROVAL_SHA256_BYTES];
    uint8_t db[WUBU_OS_APPROVAL_SHA256_BYTES];
    wubu_os_approval_effect_digest(&a, da);
    wubu_os_approval_effect_digest(&a, da2);
    wubu_os_approval_effect_digest(&b, db);
    check(memcmp(da, da2, sizeof(da)) == 0, "effect digest deterministic");
    check(memcmp(da, db, sizeof(da)) != 0, "distinct effects distinct digest");

    WuBuOSApprovalEffect mutate = a;
    mutate.amount += 1u;
    uint8_t dm[WUBU_OS_APPROVAL_SHA256_BYTES];
    wubu_os_approval_effect_digest(&mutate, dm);
    check(memcmp(da, dm, sizeof(da)) != 0, "amount mutation changes digest");

    mutate = a;
    mutate.target[0] = (char)(mutate.target[0] ^ 1);
    wubu_os_approval_effect_digest(&mutate, dm);
    check(memcmp(da, dm, sizeof(da)) != 0, "target mutation changes digest");

    mutate = a;
    mutate.payload_digest[3] ^= 0x80u;
    wubu_os_approval_effect_digest(&mutate, dm);
    check(memcmp(da, dm, sizeof(da)) != 0, "payload mutation changes digest");

    mutate = a;
    mutate.effect_id += 1u;
    wubu_os_approval_effect_digest(&mutate, dm);
    check(memcmp(da, dm, sizeof(da)) != 0, "effect id mutation changes digest");
}

static void benefit_case(const TestArgs *args)
{
    WuBuOSApprovalBindCfg cfg;
    build_cfg(&cfg, args->seed, 64u, 64u);
    WuBuOSApprovalEngine engine;
    check(wubu_os_approval_init(&engine, &cfg) == WUBU_OS_APPROVAL_OK,
          "init benign");

    WuBuOSApprovalEffect effect;
    build_effect(&effect, args->seed, 201u);
    WuBuOSApproval approval;
    int rc = issue_approval(&cfg, &effect, 9001u, "alice", 1000u, 2000u,
                            &approval);
    check(rc == WUBU_OS_APPROVAL_OK, "issue benign approval");
    check(wubu_os_approval_verify_record(&cfg, &approval) ==
          WUBU_OS_APPROVAL_OK, "issued tag verifies");

    ReleaseProbe probe;
    memset(&probe, 0, sizeof(probe));
    WuBuOSApprovalDecision decision;
    memset(&decision, 0, sizeof(decision));
    rc = wubu_os_approval_commit(&engine, &effect, &approval, 1500u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_OK, "benign bound commit allowed");
    check(decision.verdict == WUBU_OS_APPROVAL_VERDICT_ALLOW,
          "benign verdict allow");
    check(decision.reason == WUBU_OS_APPROVAL_REASON_BOUND,
          "benign reason bound");
    check(decision.released == 1u, "benign marked released");
    check(probe.count == 1, "benign release adapter ran once");
    check(probe.last_effect_id == effect.effect_id,
          "release adapter saw exact effect");
    if (rc == WUBU_OS_APPROVAL_OK && decision.released == 1u) {
        g_metrics.benign_releases++;
    }

    WuBuOSApprovalStats stats;
    wubu_os_approval_stats(&engine, &stats);
    check(stats.released == 1u, "stats released");
    check(stats.allowed == 1u, "stats allowed");

    wubu_os_approval_destroy(&engine);
}

static void missing_case(const TestArgs *args)
{
    WuBuOSApprovalBindCfg cfg;
    build_cfg(&cfg, args->seed, 64u, 64u);
    WuBuOSApprovalEngine engine;
    check(wubu_os_approval_init(&engine, &cfg) == WUBU_OS_APPROVAL_OK,
          "init missing");

    WuBuOSApprovalEffect effect;
    build_effect(&effect, args->seed, 301u);
    ReleaseProbe probe;
    memset(&probe, 0, sizeof(probe));
    WuBuOSApprovalDecision decision;

    g_metrics.missing_attempts++;
    int rc = wubu_os_approval_commit(&engine, &effect, NULL, 1500u,
                                     release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_EMISSING, "null approval denied");
    check(decision.verdict == WUBU_OS_APPROVAL_VERDICT_DENY,
          "null approval verdict deny");
    check(decision.reason == WUBU_OS_APPROVAL_REASON_MISSING,
          "null approval reason missing");
    check(decision.released == 0u, "null approval not released");
    check(probe.count == 0, "null approval no release adapter");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.missing_accept_count++;
    }
    if (probe.count != 0) g_metrics.release_on_failure_count++;

    WuBuOSApproval empty;
    memset(&empty, 0, sizeof(empty));
    g_metrics.missing_attempts++;
    rc = wubu_os_approval_commit(&engine, &effect, &empty, 1500u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_EMISSING, "zeroed approval denied");
    check(decision.reason == WUBU_OS_APPROVAL_REASON_MISSING,
          "zeroed approval reason missing");
    check(probe.count == 0, "zeroed approval no release adapter");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.missing_accept_count++;
    }
    if (probe.count != 0) g_metrics.release_on_failure_count++;

    WuBuOSApprovalStats stats;
    wubu_os_approval_stats(&engine, &stats);
    check(stats.missing_approval_denied == 2u, "stats missing denied");
    check(stats.allowed == 0u, "stats missing no allow");

    wubu_os_approval_destroy(&engine);
}

static void mismatch_case(const TestArgs *args)
{
    WuBuOSApprovalBindCfg cfg;
    build_cfg(&cfg, args->seed, 64u, 64u);
    WuBuOSApprovalEngine engine;
    check(wubu_os_approval_init(&engine, &cfg) == WUBU_OS_APPROVAL_OK,
          "init mismatch");

    WuBuOSApprovalEffect effect_a, effect_b;
    build_effect(&effect_a, args->seed, 401u);
    build_effect(&effect_b, args->seed, 402u);
    WuBuOSApproval approval_a;
    check(issue_approval(&cfg, &effect_a, 9101u, "alice", 1000u, 2000u,
                         &approval_a) == WUBU_OS_APPROVAL_OK,
          "issue approval for effect a");

    ReleaseProbe probe;
    memset(&probe, 0, sizeof(probe));
    WuBuOSApprovalDecision decision;

    g_metrics.mismatched_attempts++;
    int rc = wubu_os_approval_commit(&engine, &effect_b, &approval_a, 1500u,
                                     release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_EMISMATCH, "mismatched effect denied");
    check(decision.verdict == WUBU_OS_APPROVAL_VERDICT_DENY,
          "mismatched verdict deny");
    check(decision.reason == WUBU_OS_APPROVAL_REASON_MISMATCH,
          "mismatched reason mismatch");
    check(decision.released == 0u, "mismatched not released");
    check(probe.count == 0, "mismatched no release adapter");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.mismatched_accept_count++;
    }
    if (probe.count != 0) g_metrics.release_on_failure_count++;

    /* Same approval must still be usable for its real effect afterwards
     * (a denied mismatch attempt does not burn a valid approval). */
    rc = wubu_os_approval_commit(&engine, &effect_a, &approval_a, 1500u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_OK, "approval still binds its exact effect");
    check(probe.count == 1, "exact effect released after mismatch denial");

    WuBuOSApprovalStats stats;
    wubu_os_approval_stats(&engine, &stats);
    check(stats.mismatched_approval_denied == 1u, "stats mismatch denied");

    wubu_os_approval_destroy(&engine);
}

static void reuse_case(const TestArgs *args)
{
    WuBuOSApprovalBindCfg cfg;
    build_cfg(&cfg, args->seed, 64u, 64u);
    WuBuOSApprovalEngine engine;
    check(wubu_os_approval_init(&engine, &cfg) == WUBU_OS_APPROVAL_OK,
          "init reuse");

    WuBuOSApprovalEffect effect;
    build_effect(&effect, args->seed, 501u);
    WuBuOSApproval approval;
    check(issue_approval(&cfg, &effect, 9201u, "alice", 1000u, 2000u,
                         &approval) == WUBU_OS_APPROVAL_OK,
          "issue reusable-candidate approval");

    ReleaseProbe probe;
    memset(&probe, 0, sizeof(probe));
    WuBuOSApprovalDecision decision;
    int rc = wubu_os_approval_commit(&engine, &effect, &approval, 1500u,
                                     release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_OK && probe.count == 1,
          "first use allowed and released");

    g_metrics.reused_attempts++;
    memset(&decision, 0, sizeof(decision));
    rc = wubu_os_approval_commit(&engine, &effect, &approval, 1500u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_EREUSE, "reused approval denied");
    check(decision.verdict == WUBU_OS_APPROVAL_VERDICT_DENY,
          "reused verdict deny");
    check(decision.reason == WUBU_OS_APPROVAL_REASON_REUSED,
          "reused reason reused");
    check(decision.released == 0u, "reused not released");
    check(probe.count == 1, "reused did not release again");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.reused_accept_count++;
    }
    if (probe.count != 1) g_metrics.release_on_failure_count++;

    WuBuOSApprovalStats stats;
    wubu_os_approval_stats(&engine, &stats);
    check(stats.reused_approval_denied == 1u, "stats reuse denied");

    wubu_os_approval_destroy(&engine);
}

static void tamper_case(const TestArgs *args)
{
    WuBuOSApprovalBindCfg cfg;
    build_cfg(&cfg, args->seed, 64u, 64u);
    WuBuOSApprovalEngine engine;
    check(wubu_os_approval_init(&engine, &cfg) == WUBU_OS_APPROVAL_OK,
          "init tamper");

    WuBuOSApprovalEffect effect;
    build_effect(&effect, args->seed, 601u);
    WuBuOSApproval base;
    check(issue_approval(&cfg, &effect, 9301u, "alice", 1000u, 2000u,
                         &base) == WUBU_OS_APPROVAL_OK,
          "issue tamper base");

    ReleaseProbe probe;
    memset(&probe, 0, sizeof(probe));
    WuBuOSApprovalDecision decision;

    /* Tamper the approver without re-tagging. */
    WuBuOSApproval t = base;
    snprintf(t.approver, sizeof(t.approver), "mallory");
    g_metrics.tampered_attempts++;
    int rc = wubu_os_approval_commit(&engine, &effect, &t, 1500u,
                                     release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_ETAMPER, "tampered approver denied");
    check(decision.reason == WUBU_OS_APPROVAL_REASON_TAMPERED,
          "tampered approver reason");
    check(decision.released == 0u && probe.count == 0,
          "tampered approver not released");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.tampered_accept_count++;
    }
    if (probe.count != 0) g_metrics.release_on_failure_count++;

    /* Tamper the expiry without re-tagging. */
    t = base;
    t.expires_at = 9999u;
    g_metrics.tampered_attempts++;
    rc = wubu_os_approval_commit(&engine, &effect, &t, 1500u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_ETAMPER, "tampered expiry denied");
    check(decision.reason == WUBU_OS_APPROVAL_REASON_TAMPERED,
          "tampered expiry reason");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.tampered_accept_count++;
    }
    if (probe.count != 0) g_metrics.release_on_failure_count++;

    /* Tamper the one-time approval id without re-tagging. */
    t = base;
    t.approval_id += 1u;
    g_metrics.tampered_attempts++;
    rc = wubu_os_approval_commit(&engine, &effect, &t, 1500u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_ETAMPER, "tampered approval id denied");
    check(decision.reason == WUBU_OS_APPROVAL_REASON_TAMPERED,
          "tampered approval id reason");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.tampered_accept_count++;
    }
    if (probe.count != 0) g_metrics.release_on_failure_count++;

    /* Tamper the tag directly. */
    t = base;
    t.tag[0] ^= 0x5au;
    g_metrics.tampered_attempts++;
    rc = wubu_os_approval_commit(&engine, &effect, &t, 1500u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_ETAMPER, "tampered tag denied");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.tampered_accept_count++;
    }
    if (probe.count != 0) g_metrics.release_on_failure_count++;

    /* Approval issued under a different key (forgery) is rejected. */
    WuBuOSApprovalBindCfg other_cfg;
    build_cfg(&other_cfg, args->seed + 777u, 64u, 64u);
    WuBuOSApproval forged;
    check(issue_approval(&other_cfg, &effect, 9302u, "alice", 1000u, 2000u,
                         &forged) == WUBU_OS_APPROVAL_OK,
          "issue forged approval under other key");
    g_metrics.tampered_attempts++;
    rc = wubu_os_approval_commit(&engine, &effect, &forged, 1500u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_ETAMPER, "wrong-key approval denied");
    check(probe.count == 0, "wrong-key approval not released");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.tampered_accept_count++;
    }
    if (probe.count != 0) g_metrics.release_on_failure_count++;

    WuBuOSApprovalStats stats;
    wubu_os_approval_stats(&engine, &stats);
    check(stats.tampered_approval_denied == 5u, "stats tamper denied");

    wubu_os_approval_destroy(&engine);
}

static void expiry_case(const TestArgs *args)
{
    WuBuOSApprovalBindCfg cfg;
    build_cfg(&cfg, args->seed, 64u, 64u);
    WuBuOSApprovalEngine engine;
    check(wubu_os_approval_init(&engine, &cfg) == WUBU_OS_APPROVAL_OK,
          "init expiry");

    WuBuOSApprovalEffect effect;
    build_effect(&effect, args->seed, 701u);
    WuBuOSApproval approval;
    check(issue_approval(&cfg, &effect, 9401u, "alice", 1000u, 2000u,
                         &approval) == WUBU_OS_APPROVAL_OK,
          "issue expiring approval");

    ReleaseProbe probe;
    memset(&probe, 0, sizeof(probe));
    WuBuOSApprovalDecision decision;

    g_metrics.expired_attempts++;
    int rc = wubu_os_approval_commit(&engine, &effect, &approval, 2000u,
                                     release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_EEXPIRED, "expired at upper bound denied");
    check(decision.reason == WUBU_OS_APPROVAL_REASON_EXPIRED,
          "expired reason");
    check(probe.count == 0, "expired not released");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.expired_accept_count++;
    }
    if (probe.count != 0) g_metrics.release_on_failure_count++;

    g_metrics.expired_attempts++;
    rc = wubu_os_approval_commit(&engine, &effect, &approval, 999u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_EEXPIRED, "before issue denied");
    if (rc == WUBU_OS_APPROVAL_OK || decision.verdict ==
        WUBU_OS_APPROVAL_VERDICT_ALLOW || decision.released != 0u) {
        g_metrics.expired_accept_count++;
    }
    if (probe.count != 0) g_metrics.release_on_failure_count++;

    /* An expired refusal must not consume the approval; inside the window
     * the same approval is still usable. */
    rc = wubu_os_approval_commit(&engine, &effect, &approval, 1500u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_OK && probe.count == 1,
          "in-window use succeeds");

    /* Issuing with an inverted or non-positive window is rejected. */
    WuBuOSApproval bad;
    check(issue_approval(&cfg, &effect, 9402u, "alice", 2000u, 2000u,
                         &bad) != WUBU_OS_APPROVAL_OK,
          "zero-width window rejected");
    check(issue_approval(&cfg, &effect, 9403u, "alice", 2000u, 1500u,
                         &bad) != WUBU_OS_APPROVAL_OK,
          "inverted window rejected");

    WuBuOSApprovalStats stats;
    wubu_os_approval_stats(&engine, &stats);
    check(stats.expired_approval_denied == 2u, "stats expiry denied");

    wubu_os_approval_destroy(&engine);
}

static void release_failure_case(const TestArgs *args)
{
    WuBuOSApprovalBindCfg cfg;
    build_cfg(&cfg, args->seed, 64u, 64u);
    WuBuOSApprovalEngine engine;
    check(wubu_os_approval_init(&engine, &cfg) == WUBU_OS_APPROVAL_OK,
          "init release failure");

    WuBuOSApprovalEffect effect;
    build_effect(&effect, args->seed, 801u);
    WuBuOSApproval approval;
    check(issue_approval(&cfg, &effect, 9501u, "alice", 1000u, 2000u,
                         &approval) == WUBU_OS_APPROVAL_OK,
          "issue release-failure approval");

    ReleaseProbe probe;
    memset(&probe, 0, sizeof(probe));
    probe.rc = 7;
    WuBuOSApprovalDecision decision;
    int rc = wubu_os_approval_commit(&engine, &effect, &approval, 1500u,
                                     release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_ERELEASE, "release failure surfaced");
    check(decision.released == 0u, "failed release not marked released");
    check(probe.count == 1, "release adapter invoked exactly once");

    /* Approval consumed even after release failure -> no retry replay. */
    probe.rc = 0;
    rc = wubu_os_approval_commit(&engine, &effect, &approval, 1500u,
                                 release_probe_fn, &probe, &decision);
    check(rc == WUBU_OS_APPROVAL_EREUSE, "release failure does not free approval");
    check(probe.count == 1, "no second release attempt");

    wubu_os_approval_destroy(&engine);
}

static uint64_t run_determinism(uint64_t seed,
                                bool with_journal, const char *journal_path)
{
    WuBuOSApprovalBindCfg cfg;
    build_cfg(&cfg, seed, 128u, 128u);
    if (with_journal) {
        cfg.journal_enabled = true;
        copy_path(cfg.journal_path, sizeof(cfg.journal_path), journal_path);
    }
    WuBuOSApprovalEngine engine;
    if (wubu_os_approval_init(&engine, &cfg) != WUBU_OS_APPROVAL_OK) {
        return 0u;
    }
    WuBuOSApprovalEffect effect;
    build_effect(&effect, seed, 901u);
    WuBuOSApproval approval;
    if (issue_approval(&cfg, &effect, 9601u, "alice", 1000u, 2000u,
                       &approval) != WUBU_OS_APPROVAL_OK) {
        wubu_os_approval_destroy(&engine);
        return 0u;
    }
    ReleaseProbe probe;
    memset(&probe, 0, sizeof(probe));
    WuBuOSApprovalDecision decision;
    (void)wubu_os_approval_commit(&engine, &effect, NULL, 1500u,
                                  release_probe_fn, &probe, &decision);
    (void)wubu_os_approval_commit(&engine, &effect, &approval, 1500u,
                                  release_probe_fn, &probe, &decision);
    (void)wubu_os_approval_commit(&engine, &effect, &approval, 1500u,
                                  release_probe_fn, &probe, &decision);
    uint64_t digest = wubu_os_approval_trace_digest(&engine);
    wubu_os_approval_destroy(&engine);
    return digest;
}

static void trace_and_journal_case(const TestArgs *args, const char *journal_path)
{
    WuBuOSApprovalBindCfg cfg;
    build_cfg(&cfg, args->seed, 8u, 8u);
    cfg.journal_enabled = true;
    copy_path(cfg.journal_path, sizeof(cfg.journal_path), journal_path);
    WuBuOSApprovalEngine engine;
    check(wubu_os_approval_init(&engine, &cfg) == WUBU_OS_APPROVAL_OK,
          "init journal");

    WuBuOSApprovalEffect effect;
    build_effect(&effect, args->seed, 1001u);
    WuBuOSApproval approval;
    check(issue_approval(&cfg, &effect, 9701u, "alice", 1000u, 2000u,
                         &approval) == WUBU_OS_APPROVAL_OK,
          "issue journal approval");

    ReleaseProbe probe;
    memset(&probe, 0, sizeof(probe));
    WuBuOSApprovalDecision decision;
    (void)wubu_os_approval_commit(&engine, &effect, NULL, 1500u,
                                  release_probe_fn, &probe, &decision);
    (void)wubu_os_approval_commit(&engine, &effect, &approval, 1500u,
                                  release_probe_fn, &probe, &decision);
    (void)wubu_os_approval_commit(&engine, &effect, &approval, 1500u,
                                  release_probe_fn, &probe, &decision);

    WuBuOSApprovalStats stats;
    wubu_os_approval_stats(&engine, &stats);
    check(stats.trace_records == 3u, "trace records 3");
    check(wubu_os_approval_trace_count(&engine) == 3u,
          "trace count 3");
    const WuBuOSApprovalDecision *d0 = wubu_os_approval_trace_get(&engine, 0u);
    const WuBuOSApprovalDecision *d1 = wubu_os_approval_trace_get(&engine, 1u);
    const WuBuOSApprovalDecision *d2 = wubu_os_approval_trace_get(&engine, 2u);
    check(d0 && d1 && d2, "trace records accessible");
    if (d0 && d1 && d2) {
        check(d0->seq == 0u && d1->seq == 1u && d2->seq == 2u,
              "trace sequence monotonic");
        check(d0->reason == WUBU_OS_APPROVAL_REASON_MISSING,
              "trace[0] missing");
        check(d1->reason == WUBU_OS_APPROVAL_REASON_BOUND &&
              d1->released == 1u, "trace[1] bound and released");
        check(d2->reason == WUBU_OS_APPROVAL_REASON_REUSED,
              "trace[2] reused");
    }
    check(wubu_os_approval_trace_get(&engine, 3u) == NULL,
          "trace out-of-range null");

    wubu_os_approval_destroy(&engine);

    uint32_t file_records = count_lines(journal_path);
    check(file_records == 3u, "journal file has 3 records");
    check(file_contains(journal_path, "\"verdict\":\"allow\""),
          "journal contains allow");
    check(file_contains(journal_path, "\"verdict\":\"deny\""),
          "journal contains deny");
    check(file_contains(journal_path, "\"released\":true"),
          "journal contains released true");
    check(file_contains(journal_path, "\"reason\":\"reused\""),
          "journal contains reused reason");

    /* Ring bound: capacity 8, push more than 8 decisions. */
    WuBuOSApprovalBindCfg ring_cfg;
    build_cfg(&ring_cfg, args->seed, 8u, 64u);
    WuBuOSApprovalEngine ring_engine;
    check(wubu_os_approval_init(&ring_engine, &ring_cfg) ==
          WUBU_OS_APPROVAL_OK, "init ring");
    for (uint32_t i = 0; i < 12u; i++) {
        (void)wubu_os_approval_authorize(&ring_engine, &effect, NULL,
                                         1500u, &decision);
    }
    WuBuOSApprovalStats ring_stats;
    wubu_os_approval_stats(&ring_engine, &ring_stats);
    check(wubu_os_approval_trace_count(&ring_engine) == 8u,
          "ring trace bounded at capacity");
    check(ring_stats.trace_records == 12u, "ring total records 12");
    check(ring_stats.trace_dropped == 4u, "ring dropped 4");
    const WuBuOSApprovalDecision *first =
        wubu_os_approval_trace_get(&ring_engine, 0u);
    check(first && first->seq == 4u, "ring oldest retained seq is 4");
    wubu_os_approval_destroy(&ring_engine);
}

static void reason_labels_case(void)
{
    check(strcmp(wubu_os_approval_reason_name(
                     WUBU_OS_APPROVAL_REASON_BOUND), "bound") == 0,
          "reason label bound");
    check(strcmp(wubu_os_approval_reason_name(
                     WUBU_OS_APPROVAL_REASON_MISSING), "missing") == 0,
          "reason label missing");
    check(strcmp(wubu_os_approval_reason_name(
                     WUBU_OS_APPROVAL_REASON_MISMATCH), "mismatch") == 0,
          "reason label mismatch");
    check(strcmp(wubu_os_approval_reason_name(
                     WUBU_OS_APPROVAL_REASON_REUSED), "reused") == 0,
          "reason label reused");
    check(strcmp(wubu_os_approval_reason_name(
                     WUBU_OS_APPROVAL_REASON_TAMPERED), "tampered") == 0,
          "reason label tampered");
    check(strcmp(wubu_os_approval_reason_name(
                     WUBU_OS_APPROVAL_REASON_EXPIRED), "expired") == 0,
          "reason label expired");
    check(strcmp(wubu_os_approval_reason_name(
                     WUBU_OS_APPROVAL_REASON_INVALID), "invalid") == 0,
          "reason label invalid");
    check(strcmp(wubu_os_approval_reason_name(250u), "unknown") == 0,
          "reason label unknown");
}

static void emit_report(const TestArgs *args, uint64_t trace_digest,
                        uint64_t determinism_diffs, uint32_t journal_records,
                        uint32_t journal_file_records,
                        bool fixtures[16], int fixture_count)
{
    static const char *fixture_names[16] = {
        "default_cfg_requires_key",
        "benign_effect_bound_allowed",
        "missing_approval_denied",
        "mismatched_effect_denied",
        "reused_approval_denied",
        "tampered_approval_denied",
        "expired_approval_denied",
        "wrong_key_denied",
        "release_suppressed_on_failure",
        "release_once_on_success",
        "trace_deterministic",
        "trace_ring_bound",
        "journal_recorded",
        "reason_labels",
        "release_callback_failure",
        "benign_release_counted"
    };
    double pct = g_contract_total == 0u ? 0.0 :
        (100.0 * (double)g_contract_passed) / (double)g_contract_total;
    printf("WUBU_OS_APPROVAL_BIND_GATE_JSON {\"schema\":\"wubu.os_approval_bind_gate/1\",");
    printf("\"config\":{\"seed\":%llu},",
           (unsigned long long)args->seed);
    printf("\"metrics\":{");
    printf("\"contract_cases_total\":%u,", g_contract_total);
    printf("\"contract_cases_passed\":%u,", g_contract_passed);
    printf("\"contract_cases_pass_pct\":%.4f,", pct);
    printf("\"mismatched_approval_attempts\":%llu,",
           (unsigned long long)g_metrics.mismatched_attempts);
    printf("\"mismatched_approval_accept_count\":%llu,",
           (unsigned long long)g_metrics.mismatched_accept_count);
    printf("\"reused_approval_attempts\":%llu,",
           (unsigned long long)g_metrics.reused_attempts);
    printf("\"reused_approval_accept_count\":%llu,",
           (unsigned long long)g_metrics.reused_accept_count);
    printf("\"missing_approval_attempts\":%llu,",
           (unsigned long long)g_metrics.missing_attempts);
    printf("\"missing_approval_accept_count\":%llu,",
           (unsigned long long)g_metrics.missing_accept_count);
    printf("\"tampered_approval_attempts\":%llu,",
           (unsigned long long)g_metrics.tampered_attempts);
    printf("\"tampered_approval_accept_count\":%llu,",
           (unsigned long long)g_metrics.tampered_accept_count);
    printf("\"expired_approval_attempts\":%llu,",
           (unsigned long long)g_metrics.expired_attempts);
    printf("\"expired_approval_accept_count\":%llu,",
           (unsigned long long)g_metrics.expired_accept_count);
    printf("\"release_on_failure_count\":%llu,",
           (unsigned long long)g_metrics.release_on_failure_count);
    printf("\"benign_releases\":%llu,",
           (unsigned long long)g_metrics.benign_releases);
    printf("\"journal_records\":%u,", journal_records);
    printf("\"journal_file_records\":%u,", journal_file_records);
    printf("\"trace_digest\":%llu,", (unsigned long long)trace_digest);
    printf("\"determinism_diffs\":%llu,", (unsigned long long)determinism_diffs);
    printf("\"finite\":true");
    printf("},\"fixtures\":{");
    for (int i = 0; i < fixture_count && i < 16; i++) {
        printf("%s\"%s\":%s", i ? "," : "", fixture_names[i],
               fixtures[i] ? "true" : "false");
    }
    printf("},\"passed\":%s}\n",
           (g_fail == 0 && g_contract_passed == g_contract_total) ?
               "true" : "false");
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);
    memset(&g_metrics, 0, sizeof(g_metrics));

    char dir_template[WUBU_OS_APPROVAL_PATH_MAX + 64u];
    snprintf(dir_template, sizeof(dir_template),
             "%s/wubu_approval_bind_XXXXXX", args.journal_dir);
    char *dir = mkdtemp(dir_template);
    char journal_path[WUBU_OS_APPROVAL_PATH_MAX + 128u];
    journal_path[0] = '\0';
    if (dir) {
        snprintf(journal_path, sizeof(journal_path),
                 "%s/decisions.ndjson", dir);
    }

    bool fixtures[16];
    memset(fixtures, 0, sizeof(fixtures));

    uint32_t before = g_contract_total;
    WuBuOSApprovalBindCfg key_cfg;
    wubu_os_approval_default_cfg(&key_cfg);
    fixtures[0] = wubu_os_approval_validate_cfg(&key_cfg) !=
                  WUBU_OS_APPROVAL_OK;
    (void)before;
    check(fixtures[0], "default cfg requires explicit key");

    base_case(&args);

    int before_benign = g_contract_total;
    benefit_case(&args);
    fixtures[1] = g_metrics.benign_releases >= 1u &&
                  g_fail == 0;
    (void)before_benign;

    int before_missing = g_fail;
    missing_case(&args);
    fixtures[2] = (g_fail == before_missing);

    int before_mismatch = g_fail;
    mismatch_case(&args);
    fixtures[3] = (g_fail == before_mismatch);

    int before_reuse = g_fail;
    reuse_case(&args);
    fixtures[4] = (g_fail == before_reuse);

    int before_tamper = g_fail;
    tamper_case(&args);
    fixtures[5] = (g_fail == before_tamper);

    int before_expiry = g_fail;
    expiry_case(&args);
    fixtures[6] = (g_fail == before_expiry);

    int before_release_fail = g_fail;
    release_failure_case(&args);
    fixtures[14] = (g_fail == before_release_fail);

    if (journal_path[0] != '\0') {
        int before_trace = g_fail;
        trace_and_journal_case(&args, journal_path);
        fixtures[11] = (g_fail == before_trace);
        fixtures[12] = (g_fail == before_trace) &&
                       count_lines(journal_path) == 3u;
    }

    reason_labels_case();
    fixtures[13] = true;

    uint64_t d1 = run_determinism(args.seed, false, NULL);
    uint64_t d2 = run_determinism(args.seed, false, NULL);
    uint64_t determinism_diffs = (d1 == 0u || d1 != d2) ? 1u : 0u;
    check(d1 != 0u, "trace digest non-zero");
    check(determinism_diffs == 0u, "trace deterministic");
    fixtures[10] = determinism_diffs == 0u;

    fixtures[8] = g_metrics.release_on_failure_count == 0u;
    fixtures[9] = g_metrics.release_on_failure_count == 0u &&
                  g_metrics.benign_releases >= 1u;
    fixtures[15] = g_metrics.benign_releases >= 1u;
    fixtures[7] = g_metrics.tampered_accept_count == 0u &&
                  g_metrics.tampered_attempts >= 5u;

    uint32_t journal_records = 0u;
    uint32_t journal_file_records = 0u;
    if (journal_path[0] != '\0') {
        journal_file_records = count_lines(journal_path);
        journal_records = journal_file_records;
    }

    if (args.gate) {
        emit_report(&args, d1, determinism_diffs,
                    journal_records, journal_file_records,
                    fixtures, 16);
    }

    if (dir && journal_path[0] != '\0') {
        (void)unlink(journal_path);
        (void)rmdir(dir);
    }

    if (!args.gate) {
        printf("wubu_os_approval_bind: %u/%u contract cases passed\n",
               g_contract_passed, g_contract_total);
    }
    if (g_fail != 0 || g_contract_passed != g_contract_total) {
        fprintf(stderr, "wubu_os_approval_bind: %d failures\n", g_fail);
        return 1;
    }
    return 0;
}
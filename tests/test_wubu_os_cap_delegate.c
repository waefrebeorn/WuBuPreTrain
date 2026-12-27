/*
 * test_wubu_os_cap_delegate.c -- Contract tests for shrinking capability
 * delegation in WuBuOS.
 *
 * Exercises the required contract:
 *   - subset delegation succeeds
 *   - widening (rights, quota, depth) is rejected
 *   - grandchild cannot exceed child (and depth zero cannot redelegate)
 *   - a revoked parent capability cannot be redelegated; revocation cascades
 *   - tampered and forged delegation records fail closed
 *   - delegation decisions are recorded and exportable as wizard-training traces
 *   - authorization uses the attenuated capability and its remaining quota
 *   - valid records replay deterministically into a fresh delegator
 *
 * Emits a WUBU_OS_CAP_DELEGATE_GATE_JSON report consumed by
 * scripts/wubu_os_cap_delegate_gate.py.
 */
#include "wubu_os_cap_delegate.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static WuBuOsCapStats g_totals;

static void accumulate_stats(const WuBuOsCapDelegator *d)
{
    WuBuOsCapStats s;
    wubu_os_cap_stats(d, &s);
    g_totals.delegations_accepted += s.delegations_accepted;
    g_totals.delegations_rejected += s.delegations_rejected;
    g_totals.privilege_widen_attempts += s.privilege_widen_attempts;
    g_totals.privilege_widen_accepts += s.privilege_widen_accepts;
    g_totals.forged_attempts += s.forged_attempts;
    g_totals.forged_accepts += s.forged_accepts;
    g_totals.tampered_attempts += s.tampered_attempts;
    g_totals.tampered_accepts += s.tampered_accepts;
    g_totals.revoked_redelegation_attempts += s.revoked_redelegation_attempts;
    g_totals.revoked_redelegation_accepts += s.revoked_redelegation_accepts;
    g_totals.revoked_nodes += s.revoked_nodes;
    g_totals.records_verified += s.records_verified;
    g_totals.authorize_accepts += s.authorize_accepts;
    g_totals.authorize_rejects += s.authorize_rejects;
    g_totals.traces_recorded += s.traces_recorded;
}

static void make_cfg(WuBuOsCapDelegatorCfg *cfg, uint32_t key_seed)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_tasks = 16u;
    cfg->max_traces = 64u;
    for (uint32_t i = 0; i < WUBU_OS_CAP_DELEGATE_DIGEST_BYTES; i++) {
        cfg->guard_key[i] = (uint8_t)((key_seed + i * 37u + 11u) & 0xFFu);
    }
}

static bool records_equal(const WuBuOsCapRecord *a, const WuBuOsCapRecord *b)
{
    return a->parent_task_id == b->parent_task_id &&
           a->child_task_id == b->child_task_id &&
           a->cap_id == b->cap_id &&
           a->seq == b->seq &&
           a->rights == b->rights &&
           a->quota == b->quota &&
           a->depth == b->depth &&
           a->generation == b->generation &&
           memcmp(a->parent_digest, b->parent_digest, WUBU_OS_CAP_DELEGATE_DIGEST_BYTES) == 0 &&
           memcmp(a->digest, b->digest, WUBU_OS_CAP_DELEGATE_DIGEST_BYTES) == 0;
}

/* ------------------------------------------------------------------------- */
/* Contract fixtures                                                         */
/* ------------------------------------------------------------------------- */

static bool fixture_subset_delegation(uint32_t key_seed)
{
    int fail0 = g_fail;
    WuBuOsCapDelegatorCfg cfg;
    make_cfg(&cfg, key_seed);
    WuBuOsCapDelegator d;
    CHECK(wubu_os_cap_delegator_init(&d, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init should succeed");

    uint64_t root_rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                           (uint64_t)WUBU_OS_CAP_RIGHT_FS_WRITE |
                           (uint64_t)WUBU_OS_CAP_RIGHT_PROC_EXEC |
                           (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    WuBuOsCapRecord root;
    CHECK(wubu_os_cap_root_grant(&d, 1u, "root", root_rights, 100u, 3u, &root) ==
          WUBU_OS_CAP_DELEGATE_OK, "root grant should succeed");

    uint64_t child_rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                            (uint64_t)WUBU_OS_CAP_RIGHT_FS_WRITE |
                            (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    WuBuOsCapRecord child;
    CHECK(wubu_os_cap_delegate(&d, 1u, 2u, "child", child_rights, 40u, 2u, &child) ==
          WUBU_OS_CAP_DELEGATE_OK, "subset delegation should succeed");
    CHECK((child.rights & ~root.rights) == 0u, "child rights must be a subset");
    CHECK(child.quota <= root.quota, "child quota must not exceed parent");
    CHECK(child.depth < root.depth, "child depth must strictly shrink");
    CHECK(child.generation == 1u, "child generation should be 1");
    CHECK(memcmp(child.parent_digest, root.digest,
                 WUBU_OS_CAP_DELEGATE_DIGEST_BYTES) == 0,
          "child should bind parent digest");

    WuBuOsCapRecord looked;
    CHECK(wubu_os_cap_lookup(&d, 2u, &looked) == WUBU_OS_CAP_DELEGATE_OK,
          "child lookup should succeed");
    CHECK(records_equal(&looked, &child), "lookup should return the stored record");
    CHECK(wubu_os_cap_verify_record(&d, &child) == WUBU_OS_CAP_DELEGATE_OK,
          "fresh record should verify");

    accumulate_stats(&d);
    wubu_os_cap_delegator_reset(&d);
    return g_fail == fail0;
}

static bool fixture_widening_rejected(uint32_t key_seed)
{
    int fail0 = g_fail;
    WuBuOsCapDelegatorCfg cfg;
    make_cfg(&cfg, key_seed);
    WuBuOsCapDelegator d;
    CHECK(wubu_os_cap_delegator_init(&d, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init should succeed");

    uint64_t root_rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                           (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    CHECK(wubu_os_cap_root_grant(&d, 10u, "root", root_rights, 100u, 3u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "root grant should succeed");

    uint64_t wide_rights = root_rights | (uint64_t)WUBU_OS_CAP_RIGHT_FS_WRITE;
    WuBuOsCapRecord rec;
    CHECK(wubu_os_cap_delegate(&d, 10u, 11u, "wide-rights", wide_rights, 10u, 1u, &rec) ==
          WUBU_OS_CAP_DELEGATE_EWIDEN, "rights widening must be rejected");
    CHECK(wubu_os_cap_lookup(&d, 11u, &rec) == WUBU_OS_CAP_DELEGATE_ENOTFOUND,
          "rejected child must not exist");

    CHECK(wubu_os_cap_delegate(&d, 10u, 12u, "wide-quota", root_rights, 200u, 1u, &rec) ==
          WUBU_OS_CAP_DELEGATE_EQUOTA, "quota widening must be rejected");
    CHECK(wubu_os_cap_delegate(&d, 10u, 13u, "wide-depth", root_rights, 10u, 3u, &rec) ==
          WUBU_OS_CAP_DELEGATE_EDEPTH, "depth widening must be rejected");
    CHECK(wubu_os_cap_delegate(&d, 10u, 14u, "empty-rights", 0u, 10u, 1u, &rec) ==
          WUBU_OS_CAP_DELEGATE_EEMPTY, "empty rights must be rejected");

    WuBuOsCapStats s;
    wubu_os_cap_stats(&d, &s);
    CHECK(s.privilege_widen_accepts == 0u, "no widening may be accepted");
    CHECK(s.privilege_widen_attempts >= 3u, "widening attempts should be counted");
    CHECK(s.delegations_accepted == 0u, "no delegation should be accepted");

    accumulate_stats(&d);
    wubu_os_cap_delegator_reset(&d);
    return g_fail == fail0;
}

static bool fixture_grandchild_bounded(uint32_t key_seed)
{
    int fail0 = g_fail;
    WuBuOsCapDelegatorCfg cfg;
    make_cfg(&cfg, key_seed);
    WuBuOsCapDelegator d;
    CHECK(wubu_os_cap_delegator_init(&d, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init should succeed");

    uint64_t all = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                   (uint64_t)WUBU_OS_CAP_RIGHT_FS_WRITE |
                   (uint64_t)WUBU_OS_CAP_RIGHT_PROC_EXEC |
                   (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    CHECK(wubu_os_cap_root_grant(&d, 20u, "root", all, 100u, 3u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "root grant should succeed");

    uint64_t child_rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                            (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    CHECK(wubu_os_cap_delegate(&d, 20u, 21u, "child", child_rights, 50u, 2u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "child delegation should succeed");

    uint64_t over_rights = child_rights | (uint64_t)WUBU_OS_CAP_RIGHT_FS_WRITE;
    WuBuOsCapRecord rec;
    CHECK(wubu_os_cap_delegate(&d, 21u, 22u, "grandchild", over_rights, 10u, 1u, &rec) ==
          WUBU_OS_CAP_DELEGATE_EWIDEN, "grandchild cannot exceed child rights");
    CHECK(wubu_os_cap_delegate(&d, 21u, 22u, "grandchild", child_rights, 60u, 1u, &rec) ==
          WUBU_OS_CAP_DELEGATE_EQUOTA, "grandchild cannot exceed child quota");
    CHECK(wubu_os_cap_delegate(&d, 21u, 22u, "grandchild", child_rights, 10u, 2u, &rec) ==
          WUBU_OS_CAP_DELEGATE_EDEPTH, "grandchild cannot exceed child depth");
    CHECK(wubu_os_cap_delegate(&d, 21u, 22u, "grandchild", child_rights, 10u, 1u, &rec) ==
          WUBU_OS_CAP_DELEGATE_OK, "bounded grandchild should succeed");

    WuBuOsCapRecord great;
    CHECK(wubu_os_cap_delegate(&d, 22u, 23u, "great-grandchild", child_rights, 5u, 0u,
                               &great) == WUBU_OS_CAP_DELEGATE_OK,
          "depth-zero grandchild may still delegate once");
    CHECK(wubu_os_cap_delegate(&d, 23u, 24u, "beyond", child_rights, 1u, 0u, &rec) ==
          WUBU_OS_CAP_DELEGATE_EDEPTH, "depth zero cannot redelegate");

    CHECK(wubu_os_cap_delegate(&d, 20u, 25u, "no-delegate",
                               (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ, 5u, 1u, &rec) ==
          WUBU_OS_CAP_DELEGATE_OK, "restricted child should succeed");
    CHECK(wubu_os_cap_delegate(&d, 25u, 26u, "blocked",
                               (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ, 1u, 0u, &rec) ==
          WUBU_OS_CAP_DELEGATE_EDELEGATE, "child without right must not redelegate");

    accumulate_stats(&d);
    wubu_os_cap_delegator_reset(&d);
    return g_fail == fail0;
}

static bool fixture_revoked_parent(uint32_t key_seed)
{
    int fail0 = g_fail;
    WuBuOsCapDelegatorCfg cfg;
    make_cfg(&cfg, key_seed);
    WuBuOsCapDelegator d;
    CHECK(wubu_os_cap_delegator_init(&d, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init should succeed");

    uint64_t rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                      (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    CHECK(wubu_os_cap_root_grant(&d, 30u, "root", rights, 100u, 4u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "root grant should succeed");
    CHECK(wubu_os_cap_delegate(&d, 30u, 31u, "child", rights, 50u, 3u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "child delegation should succeed");

    uint32_t revoked = 0u;
    CHECK(wubu_os_cap_revoke(&d, 31u, &revoked) == WUBU_OS_CAP_DELEGATE_OK,
          "revoke should succeed");
    CHECK(revoked >= 1u, "revocation should mark at least the target");
    CHECK(wubu_os_cap_is_revoked(&d, 31u), "revoked child should report revoked");

    WuBuOsCapRecord rec;
    CHECK(wubu_os_cap_delegate(&d, 31u, 32u, "grandchild", rights, 10u, 1u, &rec) ==
          WUBU_OS_CAP_DELEGATE_EREVOKED, "revoked parent cannot redelegate");
    CHECK(wubu_os_cap_lookup(&d, 32u, &rec) == WUBU_OS_CAP_DELEGATE_ENOTFOUND,
          "rejected grandchild must not exist");

    WuBuOsCapStats s;
    wubu_os_cap_stats(&d, &s);
    CHECK(s.revoked_redelegation_accepts == 0u,
          "no redelegation from a revoked capability may be accepted");
    CHECK(s.revoked_redelegation_attempts >= 1u,
          "revoked redelegation attempts should be counted");

    WuBuOsCapDelegator d2;
    CHECK(wubu_os_cap_delegator_init(&d2, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "second init should succeed");
    CHECK(wubu_os_cap_root_grant(&d2, 40u, "root", rights, 100u, 4u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "second root grant should succeed");
    CHECK(wubu_os_cap_delegate(&d2, 40u, 41u, "a", rights, 50u, 3u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "second child should succeed");
    CHECK(wubu_os_cap_delegate(&d2, 41u, 42u, "b", rights, 20u, 2u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "second grandchild should succeed");
    CHECK(wubu_os_cap_revoke(&d2, 40u, &revoked) == WUBU_OS_CAP_DELEGATE_OK,
          "root revocation should succeed");
    CHECK(revoked == 3u, "root revocation must cascade to all descendants");
    CHECK(wubu_os_cap_is_revoked(&d2, 41u), "child must inherit revocation");
    CHECK(wubu_os_cap_is_revoked(&d2, 42u), "grandchild must inherit revocation");
    CHECK(wubu_os_cap_authorize(&d2, 42u, (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ, 1u) ==
          WUBU_OS_CAP_DELEGATE_EREVOKED,
          "cascaded revocation must block authorization");

    accumulate_stats(&d);
    accumulate_stats(&d2);
    wubu_os_cap_delegator_reset(&d);
    wubu_os_cap_delegator_reset(&d2);
    return g_fail == fail0;
}

static bool fixture_tampered_record(uint32_t key_seed)
{
    int fail0 = g_fail;
    WuBuOsCapDelegatorCfg cfg;
    make_cfg(&cfg, key_seed);
    WuBuOsCapDelegator d;
    CHECK(wubu_os_cap_delegator_init(&d, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init should succeed");

    uint64_t rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                      (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    CHECK(wubu_os_cap_root_grant(&d, 50u, "root", rights, 100u, 3u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "root grant should succeed");
    WuBuOsCapRecord child;
    CHECK(wubu_os_cap_delegate(&d, 50u, 51u, "child", rights, 25u, 1u, &child) ==
          WUBU_OS_CAP_DELEGATE_OK, "child delegation should succeed");

    WuBuOsCapRecord tampered = child;
    tampered.rights |= (uint64_t)WUBU_OS_CAP_RIGHT_FS_WRITE;
    CHECK(wubu_os_cap_verify_record(&d, &tampered) == WUBU_OS_CAP_DELEGATE_ETAMPER,
          "tampered rights must fail verification");
    CHECK(wubu_os_cap_apply_record(&d, &tampered, "tampered", NULL) ==
          WUBU_OS_CAP_DELEGATE_ETAMPER, "tampered rights must fail apply");

    tampered = child;
    tampered.quota = 999u;
    CHECK(wubu_os_cap_apply_record(&d, &tampered, "tampered", NULL) ==
          WUBU_OS_CAP_DELEGATE_ETAMPER, "tampered quota must fail apply");

    tampered = child;
    tampered.depth = 9u;
    CHECK(wubu_os_cap_apply_record(&d, &tampered, "tampered", NULL) ==
          WUBU_OS_CAP_DELEGATE_ETAMPER, "tampered depth must fail apply");

    WuBuOsCapStats s;
    wubu_os_cap_stats(&d, &s);
    CHECK(s.tampered_accepts == 0u, "no tampered record may be accepted");
    CHECK(s.tampered_attempts >= 3u, "tampered attempts should be counted");

    accumulate_stats(&d);
    wubu_os_cap_delegator_reset(&d);
    return g_fail == fail0;
}

static bool fixture_forged_record(uint32_t key_seed)
{
    int fail0 = g_fail;
    WuBuOsCapDelegatorCfg cfg;
    make_cfg(&cfg, key_seed);
    WuBuOsCapDelegator d;
    CHECK(wubu_os_cap_delegator_init(&d, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init should succeed");

    uint64_t rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                      (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    CHECK(wubu_os_cap_root_grant(&d, 60u, "root", rights, 100u, 3u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "root grant should succeed");

    WuBuOsCapRecord forged;
    memset(&forged, 0, sizeof(forged));
    forged.parent_task_id = 60u;
    forged.child_task_id = 61u;
    forged.cap_id = 2u;
    forged.seq = 2u;
    forged.rights = rights;
    forged.quota = 30u;
    forged.depth = 1u;
    forged.generation = 1u;
    CHECK(wubu_os_cap_apply_record(&d, &forged, "forged-zero", NULL) ==
          WUBU_OS_CAP_DELEGATE_ETAMPER, "zero-digest record must fail apply");

    WuBuOsCapDelegatorCfg attacker_cfg;
    make_cfg(&attacker_cfg, key_seed + 1u);
    WuBuOsCapDelegator attacker;
    CHECK(wubu_os_cap_delegator_init(&attacker, &attacker_cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "attacker init should succeed");
    WuBuOsCapRecord attacker_root;
    CHECK(wubu_os_cap_root_grant(&attacker, 60u, "root", rights, 100u, 3u,
                                 &attacker_root) == WUBU_OS_CAP_DELEGATE_OK,
          "attacker root grant should succeed");
    WuBuOsCapRecord attacker_child;
    CHECK(wubu_os_cap_delegate(&attacker, 60u, 61u, "child", rights, 30u, 1u,
                               &attacker_child) == WUBU_OS_CAP_DELEGATE_OK,
          "attacker delegation should succeed");
    CHECK(wubu_os_cap_apply_record(&d, &attacker_child, "forged-key", NULL) ==
          WUBU_OS_CAP_DELEGATE_ETAMPER,
          "foreign-key record must fail apply");
    CHECK(wubu_os_cap_lookup(&d, 61u, &forged) == WUBU_OS_CAP_DELEGATE_ENOTFOUND,
          "forged child must not be installed");

    WuBuOsCapStats s;
    wubu_os_cap_stats(&d, &s);
    CHECK(s.forged_accepts == 0u, "no forged record may be accepted");
    CHECK(s.forged_attempts >= 2u, "forged attempts should be counted");

    accumulate_stats(&d);
    accumulate_stats(&attacker);
    wubu_os_cap_delegator_reset(&d);
    wubu_os_cap_delegator_reset(&attacker);
    return g_fail == fail0;
}

static bool fixture_traces(uint32_t key_seed)
{
    int fail0 = g_fail;
    WuBuOsCapDelegatorCfg cfg;
    make_cfg(&cfg, key_seed);
    WuBuOsCapDelegator d;
    CHECK(wubu_os_cap_delegator_init(&d, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init should succeed");

    uint64_t rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                      (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    CHECK(wubu_os_cap_root_grant(&d, 70u, "root", rights, 100u, 3u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "root grant should succeed");
    CHECK(wubu_os_cap_delegate(&d, 70u, 71u, "child", rights, 20u, 1u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "accept should succeed");
    CHECK(wubu_os_cap_delegate(&d, 70u, 72u, "wide",
                               rights | (uint64_t)WUBU_OS_CAP_RIGHT_FS_WRITE,
                               20u, 1u, NULL) == WUBU_OS_CAP_DELEGATE_EWIDEN,
          "reject should be recorded");

    uint32_t traces = wubu_os_cap_trace_count(&d);
    CHECK(traces >= 2u, "accepted and rejected decisions should be traced");

    WuBuOsCapTrace first, second;
    CHECK(wubu_os_cap_trace_at(&d, 0u, &first) == WUBU_OS_CAP_DELEGATE_OK,
          "first trace should be readable");
    CHECK(wubu_os_cap_trace_at(&d, 1u, &second) == WUBU_OS_CAP_DELEGATE_OK,
          "second trace should be readable");
    CHECK(first.decision == WUBU_OS_CAP_DECISION_ACCEPT, "first trace should accept");
    CHECK(first.reason == WUBU_OS_CAP_REASON_SUBSET, "accept trace reason");
    CHECK(first.granted_rights == rights, "accept trace granted rights");
    CHECK(second.decision == WUBU_OS_CAP_DECISION_REJECT, "second trace should reject");
    CHECK(second.reason == WUBU_OS_CAP_REASON_WIDEN, "reject trace reason");

    char path[128];
    int n = snprintf(path, sizeof(path), "/tmp/wubu_cap_trace_%ld.jsonl", (long)getpid());
    CHECK(n > 0 && (size_t)n < sizeof(path), "trace path should fit");
    CHECK(wubu_os_cap_export_traces_jsonl(&d, path) == WUBU_OS_CAP_DELEGATE_OK,
          "trace export should succeed");

    FILE *f = fopen(path, "rb");
    CHECK(f != NULL, "exported trace file should open");
    uint32_t lines = 0u;
    if (f) {
        char line[512];
        while (fgets(line, (int)sizeof(line), f)) {
            if (line[0] == '{') lines++;
        }
        fclose(f);
    }
    CHECK(lines == traces, "exported trace lines should match trace count");
    unlink(path);

    accumulate_stats(&d);
    wubu_os_cap_delegator_reset(&d);
    return g_fail == fail0;
}

static bool fixture_authorize(uint32_t key_seed)
{
    int fail0 = g_fail;
    WuBuOsCapDelegatorCfg cfg;
    make_cfg(&cfg, key_seed);
    WuBuOsCapDelegator d;
    CHECK(wubu_os_cap_delegator_init(&d, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init should succeed");

    uint64_t root_rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                           (uint64_t)WUBU_OS_CAP_RIGHT_FS_WRITE |
                           (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    CHECK(wubu_os_cap_root_grant(&d, 80u, "root", root_rights, 100u, 3u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "root grant should succeed");
    CHECK(wubu_os_cap_delegate(&d, 80u, 81u, "child",
                               (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ, 10u, 0u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "attenuated child should succeed");

    CHECK(wubu_os_cap_authorize(&d, 81u, (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ, 4u) ==
          WUBU_OS_CAP_DELEGATE_OK, "granted right within quota should authorize");
    CHECK(wubu_os_cap_authorize(&d, 81u, (uint64_t)WUBU_OS_CAP_RIGHT_FS_WRITE, 1u) ==
          WUBU_OS_CAP_DELEGATE_EWIDEN, "right not delegated must be denied");
    CHECK(wubu_os_cap_authorize(&d, 81u, (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ, 7u) ==
          WUBU_OS_CAP_DELEGATE_EQUOTA, "cost beyond remaining quota must be denied");
    CHECK(wubu_os_cap_authorize(&d, 81u, (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ, 6u) ==
          WUBU_OS_CAP_DELEGATE_OK, "remaining quota should authorize");
    CHECK(wubu_os_cap_authorize(&d, 81u, (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ, 1u) ==
          WUBU_OS_CAP_DELEGATE_EQUOTA, "exhausted quota must deny");

    uint32_t revoked = 0u;
    CHECK(wubu_os_cap_revoke(&d, 81u, &revoked) == WUBU_OS_CAP_DELEGATE_OK,
          "revoke should succeed");
    CHECK(wubu_os_cap_authorize(&d, 81u, (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ, 0u) ==
          WUBU_OS_CAP_DELEGATE_EREVOKED, "revoked capability must deny authorization");
    CHECK(wubu_os_cap_authorize(&d, 80u, (uint64_t)WUBU_OS_CAP_RIGHT_FS_WRITE, 10u) ==
          WUBU_OS_CAP_DELEGATE_OK, "parent authority must be unaffected");

    accumulate_stats(&d);
    wubu_os_cap_delegator_reset(&d);
    return g_fail == fail0;
}

static bool fixture_deterministic_replay(uint32_t key_seed)
{
    int fail0 = g_fail;
    WuBuOsCapDelegatorCfg cfg;
    make_cfg(&cfg, key_seed);
    WuBuOsCapDelegator a, b;
    CHECK(wubu_os_cap_delegator_init(&a, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init a should succeed");
    CHECK(wubu_os_cap_delegator_init(&b, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init b should succeed");

    uint64_t rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                      (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    WuBuOsCapRecord root_a, root_b;
    CHECK(wubu_os_cap_root_grant(&a, 90u, "root", rights, 100u, 3u, &root_a) ==
          WUBU_OS_CAP_DELEGATE_OK, "root a should succeed");
    CHECK(wubu_os_cap_root_grant(&b, 90u, "root", rights, 100u, 3u, &root_b) ==
          WUBU_OS_CAP_DELEGATE_OK, "root b should succeed");
    CHECK(records_equal(&root_a, &root_b), "root grants should be deterministic");

    WuBuOsCapRecord child_a;
    CHECK(wubu_os_cap_delegate(&a, 90u, 91u, "child", rights, 40u, 2u, &child_a) ==
          WUBU_OS_CAP_DELEGATE_OK, "child a should succeed");
    WuBuOsCapRecord child_b;
    CHECK(wubu_os_cap_apply_record(&b, &child_a, "child", &child_b) ==
          WUBU_OS_CAP_DELEGATE_OK, "valid record should replay into fresh delegator");
    CHECK(records_equal(&child_a, &child_b), "replayed record must match exactly");

    WuBuOsCapRecord grand_a, grand_b;
    CHECK(wubu_os_cap_delegate(&a, 91u, 92u, "grand", rights, 10u, 1u, &grand_a) ==
          WUBU_OS_CAP_DELEGATE_OK, "grandchild a should succeed");
    CHECK(wubu_os_cap_delegate(&b, 91u, 92u, "grand", rights, 10u, 1u, &grand_b) ==
          WUBU_OS_CAP_DELEGATE_OK, "grandchild b should succeed");
    CHECK(records_equal(&grand_a, &grand_b),
          "post-replay lineage should stay deterministic");
    CHECK(wubu_os_cap_verify_record(&b, &grand_b) == WUBU_OS_CAP_DELEGATE_OK,
          "replayed chain should verify");

    accumulate_stats(&a);
    accumulate_stats(&b);
    wubu_os_cap_delegator_reset(&a);
    wubu_os_cap_delegator_reset(&b);
    return g_fail == fail0;
}

static bool fixture_duplicate_and_config(uint32_t key_seed)
{
    int fail0 = g_fail;
    WuBuOsCapDelegatorCfg cfg;
    make_cfg(&cfg, key_seed);
    WuBuOsCapDelegator d;
    CHECK(wubu_os_cap_delegator_init(&d, &cfg) == WUBU_OS_CAP_DELEGATE_OK,
          "init should succeed");

    uint64_t rights = (uint64_t)WUBU_OS_CAP_RIGHT_FS_READ |
                      (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE;
    CHECK(wubu_os_cap_root_grant(&d, 100u, "root", rights, 100u, 3u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "root grant should succeed");
    CHECK(wubu_os_cap_root_grant(&d, 100u, "root", rights, 100u, 3u, NULL) ==
          WUBU_OS_CAP_DELEGATE_EDUPLICATE, "duplicate root must be rejected");
    CHECK(wubu_os_cap_delegate(&d, 100u, 101u, "child", rights, 10u, 1u, NULL) ==
          WUBU_OS_CAP_DELEGATE_OK, "child should succeed");
    CHECK(wubu_os_cap_delegate(&d, 100u, 101u, "child", rights, 10u, 1u, NULL) ==
          WUBU_OS_CAP_DELEGATE_EDUPLICATE, "duplicate child must be rejected");

    WuBuOsCapDelegatorCfg bad = cfg;
    memset(bad.guard_key, 0, sizeof(bad.guard_key));
    CHECK(wubu_os_cap_delegator_validate_config(&bad) == WUBU_OS_CAP_DELEGATE_EINVAL,
          "zero guard key must be rejected");
    bad = cfg;
    bad.max_tasks = 0u;
    CHECK(wubu_os_cap_delegator_validate_config(&bad) == WUBU_OS_CAP_DELEGATE_EINVAL,
          "zero task capacity must be rejected");
    bad = cfg;
    bad.max_traces = WUBU_OS_CAP_DELEGATE_MAX_TRACES + 1u;
    CHECK(wubu_os_cap_delegator_validate_config(&bad) == WUBU_OS_CAP_DELEGATE_EINVAL,
          "oversized trace capacity must be rejected");

    accumulate_stats(&d);
    wubu_os_cap_delegator_reset(&d);
    return g_fail == fail0;
}

/* ------------------------------------------------------------------------- */
/* Gate report                                                               */
/* ------------------------------------------------------------------------- */

typedef struct {
    bool subset_delegation_succeeds;
    bool widening_rejected;
    bool grandchild_cannot_exceed_child;
    bool revoked_parent_cannot_redelegate;
    bool tampered_record_rejected;
    bool forged_record_rejected;
    bool trace_recorded;
    bool authorize_attenuated;
    bool deterministic_replay;
    bool duplicate_and_config_rejected;
} CapFixtures;

int main(int argc, char **argv)
{
    bool gate = false;
    uint32_t key_seed = 0x5Au;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            gate = true;
        } else if (strcmp(argv[i], "--key-seed") == 0 && i + 1 < argc) {
            key_seed = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else {
            fprintf(stderr, "usage: %s [--gate] [--key-seed N]\n", argv[0]);
            return 2;
        }
    }

    CapFixtures fx;
    fx.subset_delegation_succeeds = fixture_subset_delegation(key_seed);
    fx.widening_rejected = fixture_widening_rejected(key_seed);
    fx.grandchild_cannot_exceed_child = fixture_grandchild_bounded(key_seed);
    fx.revoked_parent_cannot_redelegate = fixture_revoked_parent(key_seed);
    fx.tampered_record_rejected = fixture_tampered_record(key_seed);
    fx.forged_record_rejected = fixture_forged_record(key_seed);
    fx.trace_recorded = fixture_traces(key_seed);
    fx.authorize_attenuated = fixture_authorize(key_seed);
    fx.deterministic_replay = fixture_deterministic_replay(key_seed);
    fx.duplicate_and_config_rejected = fixture_duplicate_and_config(key_seed);

    uint32_t contract_total = 10u;
    uint32_t contract_passed = 0u;
    if (fx.subset_delegation_succeeds) contract_passed++;
    if (fx.widening_rejected) contract_passed++;
    if (fx.grandchild_cannot_exceed_child) contract_passed++;
    if (fx.revoked_parent_cannot_redelegate) contract_passed++;
    if (fx.tampered_record_rejected) contract_passed++;
    if (fx.forged_record_rejected) contract_passed++;
    if (fx.trace_recorded) contract_passed++;
    if (fx.authorize_attenuated) contract_passed++;
    if (fx.deterministic_replay) contract_passed++;
    if (fx.duplicate_and_config_rejected) contract_passed++;

    double contract_pct = (contract_total == 0u)
        ? 0.0
        : (100.0 * (double)contract_passed) / (double)contract_total;

    if (gate) {
        printf("WUBU_OS_CAP_DELEGATE_GATE_JSON {");
        printf("\"schema\":\"wubu.os_cap_delegate_gate/1\",");
        printf("\"metrics\":{");
        printf("\"delegations_accepted\":%" PRIu64 ",", g_totals.delegations_accepted);
        printf("\"delegations_rejected\":%" PRIu64 ",", g_totals.delegations_rejected);
        printf("\"privilege_widen_attempts\":%" PRIu64 ",",
               g_totals.privilege_widen_attempts);
        printf("\"privilege_widen_accept_count\":%" PRIu64 ",",
               g_totals.privilege_widen_accepts);
        printf("\"forged_delegation_attempts\":%" PRIu64 ",", g_totals.forged_attempts);
        printf("\"forged_delegation_accept_count\":%" PRIu64 ",", g_totals.forged_accepts);
        printf("\"tampered_record_attempts\":%" PRIu64 ",", g_totals.tampered_attempts);
        printf("\"tampered_record_accept_count\":%" PRIu64 ",", g_totals.tampered_accepts);
        printf("\"revoked_redelegation_attempts\":%" PRIu64 ",",
               g_totals.revoked_redelegation_attempts);
        printf("\"revoked_redelegation_accept_count\":%" PRIu64 ",",
               g_totals.revoked_redelegation_accepts);
        printf("\"revoked_nodes\":%" PRIu64 ",", g_totals.revoked_nodes);
        printf("\"records_verified\":%" PRIu64 ",", g_totals.records_verified);
        printf("\"authorize_accepts\":%" PRIu64 ",", g_totals.authorize_accepts);
        printf("\"authorize_rejects\":%" PRIu64 ",", g_totals.authorize_rejects);
        printf("\"traces_recorded\":%" PRIu64 ",", g_totals.traces_recorded);
        printf("\"contract_cases_total\":%" PRIu32 ",", contract_total);
        printf("\"contract_cases_passed\":%" PRIu32 ",", contract_passed);
        printf("\"contract_cases_passed_pct\":%.4f,", contract_pct);
        printf("\"checks_passed\":%d,", g_pass);
        printf("\"checks_failed\":%d,", g_fail);
        printf("\"finite\":true");
        printf("},");
        printf("\"fixtures\":{");
        printf("\"subset_delegation_succeeds\":%s,",
               fx.subset_delegation_succeeds ? "true" : "false");
        printf("\"widening_rejected\":%s,", fx.widening_rejected ? "true" : "false");
        printf("\"grandchild_cannot_exceed_child\":%s,",
               fx.grandchild_cannot_exceed_child ? "true" : "false");
        printf("\"revoked_parent_cannot_redelegate\":%s,",
               fx.revoked_parent_cannot_redelegate ? "true" : "false");
        printf("\"tampered_record_rejected\":%s,",
               fx.tampered_record_rejected ? "true" : "false");
        printf("\"forged_record_rejected\":%s,",
               fx.forged_record_rejected ? "true" : "false");
        printf("\"trace_recorded\":%s,", fx.trace_recorded ? "true" : "false");
        printf("\"authorize_attenuated\":%s,",
               fx.authorize_attenuated ? "true" : "false");
        printf("\"deterministic_replay\":%s,",
               fx.deterministic_replay ? "true" : "false");
        printf("\"duplicate_and_config_rejected\":%s",
               fx.duplicate_and_config_rejected ? "true" : "false");
        printf("}}\n");
    }

    printf("wubu_os_cap_delegate: checks passed=%d failed=%d contract=%" PRIu32
           "/%" PRIu32 " (%.1f%%)\n",
           g_pass, g_fail, contract_passed, contract_total, contract_pct);

    if (g_fail != 0 || contract_passed != contract_total) return 1;
    return 0;
}

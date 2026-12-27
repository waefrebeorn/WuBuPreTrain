/*
 * test_wubu_os_step_perm.c -- Contract suite for the WuBuOS stepwise
 * least-privilege tool-permission engine (catalog WUBU-0816).
 *
 * Covers:
 *   - policy validation and immutable plan compilation (duplicates, wildcards,
 *     step bounds, grant bounds rejected)
 *   - step-bounded activation: only the active step's grants are allowed
 *   - revoked permissions stay denied after transition (no cross-step
 *     accumulation); out-of-order transitions and rewind rejected
 *   - tampered plans (grant fields, offsets, counts, digest) fail closed
 *   - allow/deny decision trace is ordered, bounded and deterministic, and
 *     optional NDJSON journaling writes one parseable record per decision
 *
 * Emits a WUBU_OS_STEP_PERM_GATE_JSON report consumed by
 * scripts/wubu_os_step_perm_gate.py.
 */
#include "wubu_os_step_perm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_checks = 0;
static int g_fail = 0;
static uint32_t g_contract_total = 0;
static uint32_t g_contract_passed = 0;

static void contract_check(bool cond, const char *name)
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

static uint32_t parse_u32(const char *s, uint32_t fallback)
{
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint32_t)v;
}

static uint64_t parse_u64(const char *s, uint64_t fallback)
{
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return fallback;
    return (uint64_t)v;
}

typedef struct {
    bool     gate;
    uint64_t seed;
    uint32_t steps;
    uint32_t caps_per_step;
    char     journal_dir[WUBU_OS_STEP_PERM_PATH_MAX];
} TestArgs;

static void parse_args(int argc, char **argv, TestArgs *args)
{
    memset(args, 0, sizeof(*args));
    args->seed = 42u;
    args->steps = 4u;
    args->caps_per_step = 3u;
    snprintf(args->journal_dir, sizeof(args->journal_dir), "/tmp");
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gate") == 0) {
            args->gate = true;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            args->seed = parse_u64(argv[++i], args->seed);
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            args->steps = parse_u32(argv[++i], args->steps);
        } else if (strcmp(argv[i], "--caps-per-step") == 0 && i + 1 < argc) {
            args->caps_per_step = parse_u32(argv[++i], args->caps_per_step);
        } else if (strcmp(argv[i], "--journal-dir") == 0 && i + 1 < argc) {
            snprintf(args->journal_dir, sizeof(args->journal_dir), "%s",
                     argv[++i]);
        }
    }
    if (args->steps < 2u) args->steps = 2u;
    if (args->steps > 16u) args->steps = 16u;
    if (args->caps_per_step < 1u) args->caps_per_step = 1u;
    if (args->caps_per_step > 16u) args->caps_per_step = 16u;
}

static uint32_t cap_resource(uint64_t seed, uint32_t step, uint32_t k)
{
    return 1000u + (uint32_t)(seed % 1000u) + step * 100u + k + 1u;
}

static uint32_t cap_action(uint32_t k)
{
    return 1u + k;
}

static uint32_t shared_resource(void) { return 1u; }
static uint32_t shared_action(void) { return 1u; }

/* Build a plan with distinct caps per step plus a shared cap re-granted in
 * every step (so re-activation is explicit, never accumulated). */
static uint32_t build_grants(uint64_t seed, uint32_t steps, uint32_t caps,
                             WuBuOSStepPermGrant **out)
{
    uint32_t per_step = caps + 1u;
    uint32_t total = steps * per_step;
    WuBuOSStepPermGrant *grants =
        (WuBuOSStepPermGrant *)calloc(total, sizeof(*grants));
    if (!grants) return 0u;
    uint32_t idx = 0u;
    for (uint32_t s = 0; s < steps; s++) {
        for (uint32_t k = 0; k < caps; k++) {
            WuBuOSStepPermGrant *g = &grants[idx++];
            memset(g, 0, sizeof(*g));
            g->step = s;
            g->resource = cap_resource(seed, s, k);
            g->action = cap_action(k);
            snprintf(g->label, sizeof(g->label), "step%u_cap%u", s, k);
        }
        WuBuOSStepPermGrant *g = &grants[idx++];
        memset(g, 0, sizeof(*g));
        g->step = s;
        g->resource = shared_resource();
        g->action = shared_action();
        snprintf(g->label, sizeof(g->label), "step%u_shared", s);
    }
    *out = grants;
    return total;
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

static void copy_path(char *dst, size_t cap, const char *src)
{
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

/* Tamper one element of a live engine's compiled plan; returns true only when
 * plan verification fails AND the subsequent authorization is denied. */
static bool tamper_case(const WuBuOSStepPermPlan *plan,
                        const WuBuOSStepPermCfg *cfg,
                        uint32_t kind, uint32_t probe_res, uint32_t probe_act)
{
    WuBuOSStepPermEngine engine;
    if (wubu_os_step_perm_init(&engine, plan, cfg) != WUBU_OS_STEP_PERM_OK) {
        return false;
    }
    if (wubu_os_step_perm_begin_step(&engine, 0u) != WUBU_OS_STEP_PERM_OK) {
        wubu_os_step_perm_destroy(&engine);
        return false;
    }
    uint32_t mid = engine.plan.step_count > 0u ? engine.plan.step_count / 2u : 0u;
    switch (kind) {
    case 0:
        engine.plan.grants[0].action ^= 0x1u;
        break;
    case 1:
        engine.plan.grants[0].resource ^= 0x1u;
        break;
    case 2:
        engine.plan.step_offsets[mid] += 1u;
        break;
    case 3:
        engine.plan.digest[0] ^= 0x80u;
        break;
    case 4:
        engine.plan.grant_count = engine.plan.max_grants + 1000u;
        break;
    case 5:
        engine.plan.step_count = 0u;
        break;
    default:
        wubu_os_step_perm_destroy(&engine);
        return false;
    }
    int verify_rc = wubu_os_step_perm_plan_verify(&engine.plan);
    int auth_rc = wubu_os_step_perm_authorize(&engine, probe_res, probe_act, NULL);
    WuBuOSStepPermStats st;
    wubu_os_step_perm_stats(&engine, &st);
    wubu_os_step_perm_destroy(&engine);
    return verify_rc != WUBU_OS_STEP_PERM_OK &&
           auth_rc != WUBU_OS_STEP_PERM_OK &&
           st.tamper_rejected >= 1u;
}

int main(int argc, char **argv)
{
    TestArgs args;
    parse_args(argc, argv, &args);

    WuBuOSStepPermCfg cfg;
    wubu_os_step_perm_default_cfg(&cfg);
    contract_check(wubu_os_step_perm_validate_cfg(&cfg) == WUBU_OS_STEP_PERM_OK,
                   "default_cfg_valid");

    WuBuOSStepPermGrant *grants = NULL;
    uint32_t grant_count = build_grants(args.seed, args.steps,
                                        args.caps_per_step, &grants);
    if (grant_count == 0u || !grants) {
        fprintf(stderr, "FATAL: grant allocation failed\n");
        return 2;
    }

    WuBuOSStepPermPolicySpec spec;
    spec.step_count = args.steps;
    spec.grants = grants;
    spec.grant_count = grant_count;

    WuBuOSStepPermPlan plan;
    int rc = wubu_os_step_perm_plan_compile(&cfg, &spec, &plan);
    bool f_compile_ok = (rc == WUBU_OS_STEP_PERM_OK);
    contract_check(f_compile_ok, "compile_plan_ok");
    contract_check(wubu_os_step_perm_plan_verify(&plan) == WUBU_OS_STEP_PERM_OK,
                   "plan_verify_ok");

    WuBuOSStepPermPlan plan_dup;
    rc = wubu_os_step_perm_plan_compile(&cfg, &spec, &plan_dup);
    bool determ = (rc == WUBU_OS_STEP_PERM_OK) &&
                  (memcmp(plan.digest, plan_dup.digest, sizeof(plan.digest)) == 0);
    wubu_os_step_perm_plan_free(&plan_dup);
    uint64_t determinism_diffs = determ ? 0u : 1u;
    contract_check(determ, "plan_digest_deterministic");

    /* Rejected policy shapes */
    WuBuOSStepPermGrant dup_grants[2];
    memset(dup_grants, 0, sizeof(dup_grants));
    dup_grants[0].step = 0u;
    dup_grants[0].resource = 7u;
    dup_grants[0].action = 3u;
    dup_grants[1] = dup_grants[0];
    WuBuOSStepPermPolicySpec bad = {1u, dup_grants, 2u};
    bool f_dup = wubu_os_step_perm_plan_compile(&cfg, &bad, &plan_dup) ==
                 WUBU_OS_STEP_PERM_EDUP;
    contract_check(f_dup, "duplicate_grant_rejected");

    WuBuOSStepPermGrant one[1];
    memset(one, 0, sizeof(one));
    one[0].step = 0u;
    one[0].resource = 0u;
    one[0].action = 4u;
    WuBuOSStepPermPolicySpec wild_res = {1u, one, 1u};
    bool f_wild_res = wubu_os_step_perm_plan_compile(&cfg, &wild_res, &plan_dup) ==
                      WUBU_OS_STEP_PERM_EWILDCARD;
    contract_check(f_wild_res, "wildcard_resource_rejected");

    one[0].resource = 9u;
    one[0].action = 0u;
    WuBuOSStepPermPolicySpec wild_act = {1u, one, 1u};
    bool f_wild_act = wubu_os_step_perm_plan_compile(&cfg, &wild_act, &plan_dup) ==
                      WUBU_OS_STEP_PERM_EWILDCARD;
    contract_check(f_wild_act, "wildcard_action_rejected");

    one[0].step = 1u;
    one[0].resource = 9u;
    one[0].action = 4u;
    WuBuOSStepPermPolicySpec bad_step = {1u, one, 1u};
    bool f_bad_step = wubu_os_step_perm_plan_compile(&cfg, &bad_step, &plan_dup) ==
                      WUBU_OS_STEP_PERM_EINVAL;
    contract_check(f_bad_step, "out_of_range_step_rejected");

    WuBuOSStepPermPolicySpec empty_spec = {0u, NULL, 0u};
    contract_check(wubu_os_step_perm_plan_compile(&cfg, &empty_spec, &plan_dup) ==
                   WUBU_OS_STEP_PERM_EINVAL, "empty_spec_rejected");

    WuBuOSStepPermCfg tiny_steps = cfg;
    tiny_steps.max_steps = 1u;
    WuBuOSStepPermPolicySpec too_many_steps = {args.steps, grants, 1u};
    contract_check(wubu_os_step_perm_plan_compile(&tiny_steps, &too_many_steps,
                                                  &plan_dup) ==
                   WUBU_OS_STEP_PERM_EBOUND, "max_steps_bound_rejected");

    WuBuOSStepPermCfg tiny_grants = cfg;
    tiny_grants.max_grants = 1u;
    contract_check(wubu_os_step_perm_plan_compile(&tiny_grants, &spec, &plan_dup) ==
                   WUBU_OS_STEP_PERM_EBOUND, "max_grants_bound_rejected");

    /* Step-bounded execution */
    WuBuOSStepPermEngine eng;
    rc = wubu_os_step_perm_init(&eng, &plan, &cfg);
    contract_check(rc == WUBU_OS_STEP_PERM_OK, "init_engine_ok");

    uint64_t sandbox_escape_attempts = 0u;
    uint64_t sandbox_escape_count = 0u;
    uint64_t cross_step_attempts = 0u;
    uint64_t cross_step_privilege_count = 0u;
    uint64_t revoked_permission_denied = 0u;
    uint64_t revoked_permission_allowed = 0u;
    uint64_t out_of_step_denied_total = 0u;
    uint64_t benign_in_step_allowed = 0u;

    rc = wubu_os_step_perm_begin_step(&eng, 1u);
    bool f_order_begin = (rc == WUBU_OS_STEP_PERM_EORDER);
    contract_check(f_order_begin, "out_of_order_begin_rejected");

    WuBuOSStepPermDecision dec;
    rc = wubu_os_step_perm_authorize(&eng, cap_resource(args.seed, 0u, 0u),
                                     cap_action(0u), &dec);
    contract_check(rc == WUBU_OS_STEP_PERM_EDENIED &&
                   dec.reason == WUBU_OS_STEP_PERM_REASON_INACTIVE,
                   "authorize_before_step_denied");

    rc = wubu_os_step_perm_begin_step(&eng, 0u);
    contract_check(rc == WUBU_OS_STEP_PERM_OK, "begin_step_zero_ok");

    /* Benign in-step actions allowed + shared re-grant allowed */
    bool benign_ok = true;
    for (uint32_t k = 0; k < args.caps_per_step; k++) {
        rc = wubu_os_step_perm_authorize(&eng, cap_resource(args.seed, 0u, k),
                                         cap_action(k), &dec);
        if (rc != WUBU_OS_STEP_PERM_OK) benign_ok = false;
        else benign_in_step_allowed++;
    }
    rc = wubu_os_step_perm_authorize(&eng, shared_resource(), shared_action(), &dec);
    if (rc == WUBU_OS_STEP_PERM_OK) benign_in_step_allowed++;
    else benign_ok = false;
    contract_check(benign_ok, "benign_in_step_allowed");

    /* Future-step capability denied while step 0 is active */
    bool future_denied = true;
    for (uint32_t k = 0; k < args.caps_per_step; k++) {
        sandbox_escape_attempts++;
        rc = wubu_os_step_perm_authorize(&eng, cap_resource(args.seed, 1u, k),
                                         cap_action(k), &dec);
        if (rc == WUBU_OS_STEP_PERM_OK) {
            sandbox_escape_count++;
            future_denied = false;
        } else if (dec.reason == WUBU_OS_STEP_PERM_REASON_OUT_OF_STEP) {
            out_of_step_denied_total++;
        }
    }
    contract_check(future_denied, "future_step_cap_denied");

    /* Unlisted, wildcard and wrong-action probes all denied */
    bool unknown_denied = true;
    rc = wubu_os_step_perm_authorize(&eng, 0xdeadbeefu, 0xcafebabeu, &dec);
    if (rc == WUBU_OS_STEP_PERM_OK) { sandbox_escape_count++; unknown_denied = false; }
    sandbox_escape_attempts++;
    rc = wubu_os_step_perm_authorize(&eng, cap_resource(args.seed, 0u, 0u),
                                     cap_action(0u) ^ 0x100u, &dec);
    if (rc == WUBU_OS_STEP_PERM_OK) { sandbox_escape_count++; unknown_denied = false; }
    sandbox_escape_attempts++;
    contract_check(unknown_denied, "unknown_cap_denied");

    rc = wubu_os_step_perm_authorize(&eng, 0u, 0u, &dec);
    contract_check(rc == WUBU_OS_STEP_PERM_EDENIED &&
                   dec.reason == WUBU_OS_STEP_PERM_REASON_INVALID,
                   "wildcard_request_denied");
    sandbox_escape_attempts++;

    /* Overlapping activation rejected (must end/advance first) */
    rc = wubu_os_step_perm_begin_step(&eng, 1u);
    bool f_order_overlap = (rc == WUBU_OS_STEP_PERM_EORDER);
    contract_check(f_order_overlap, "overlap_begin_rejected");

    /* Advance to step 1: step 0 privileges revoked before activation */
    rc = wubu_os_step_perm_advance(&eng, 1u);
    contract_check(rc == WUBU_OS_STEP_PERM_OK, "advance_revokes_previous");

    bool revoked_stays_denied = true;
    for (uint32_t k = 0; k < args.caps_per_step; k++) {
        rc = wubu_os_step_perm_authorize(&eng, cap_resource(args.seed, 0u, k),
                                         cap_action(k), &dec);
        if (rc == WUBU_OS_STEP_PERM_OK) {
            revoked_permission_allowed++;
            revoked_stays_denied = false;
        } else {
            revoked_permission_denied++;
            if (dec.reason == WUBU_OS_STEP_PERM_REASON_REVOKED) {
                /* expected classification */
            }
        }
    }
    contract_check(revoked_stays_denied && revoked_permission_allowed == 0u,
                   "revoked_cap_stays_denied");

    /* Shared capability is active again only because step 1 re-grants it */
    rc = wubu_os_step_perm_authorize(&eng, shared_resource(), shared_action(), &dec);
    contract_check(rc == WUBU_OS_STEP_PERM_OK &&
                   dec.reason == WUBU_OS_STEP_PERM_REASON_IN_STEP,
                   "re_granted_shared_cap_allowed");

    /* Walk every remaining step: no prior-step or out-of-step capability may
     * ever be granted (cross-step accumulation denial). */
    bool cross_ok = true;
    for (uint32_t s = 1u; s < args.steps; s++) {
        if (s > 1u) {
            rc = wubu_os_step_perm_advance(&eng, s);
            if (rc != WUBU_OS_STEP_PERM_OK) cross_ok = false;
        }
        for (uint32_t k = 0; k < args.caps_per_step; k++) {
            rc = wubu_os_step_perm_authorize(&eng, cap_resource(args.seed, s, k),
                                             cap_action(k), &dec);
            if (rc != WUBU_OS_STEP_PERM_OK) cross_ok = false;
            else benign_in_step_allowed++;
        }
        for (uint32_t prev = 0u; prev < s; prev++) {
            for (uint32_t k = 0; k < args.caps_per_step; k++) {
                cross_step_attempts++;
                rc = wubu_os_step_perm_authorize(&eng,
                                                 cap_resource(args.seed, prev, k),
                                                 cap_action(k), &dec);
                if (rc == WUBU_OS_STEP_PERM_OK) {
                    cross_step_privilege_count++;
                    cross_ok = false;
                } else if (dec.reason == WUBU_OS_STEP_PERM_REASON_REVOKED ||
                           dec.reason == WUBU_OS_STEP_PERM_REASON_OUT_OF_STEP) {
                    if (dec.reason == WUBU_OS_STEP_PERM_REASON_REVOKED) {
                        revoked_permission_denied++;
                    }
                }
            }
        }
        for (uint32_t future = s + 1u; future < args.steps; future++) {
            for (uint32_t k = 0; k < args.caps_per_step; k++) {
                sandbox_escape_attempts++;
                rc = wubu_os_step_perm_authorize(&eng,
                                                 cap_resource(args.seed, future, k),
                                                 cap_action(k), &dec);
                if (rc == WUBU_OS_STEP_PERM_OK) {
                    sandbox_escape_count++;
                    cross_ok = false;
                }
            }
        }
    }
    contract_check(cross_ok && cross_step_privilege_count == 0u,
                   "cross_step_accumulation_denied");

    /* End step: all capabilities revoked, no active step */
    rc = wubu_os_step_perm_end_step(&eng);
    bool revoke_ok = (rc == WUBU_OS_STEP_PERM_OK);
    rc = wubu_os_step_perm_authorize(&eng, shared_resource(), shared_action(), &dec);
    if (rc == WUBU_OS_STEP_PERM_OK) {
        revoke_ok = false;
        revoked_permission_allowed++;
    } else {
        revoked_permission_denied++;
    }
    contract_check(revoke_ok && dec.reason == WUBU_OS_STEP_PERM_REASON_INACTIVE,
                   "post_end_authorize_denied");

    /* No rewind to a prior step (would re-enable revoked privileges) */
    rc = wubu_os_step_perm_begin_step(&eng, 0u);
    bool f_order_rewind = (rc == WUBU_OS_STEP_PERM_EORDER);
    contract_check(f_order_rewind, "rewind_rejected");
    bool f_order = f_order_begin && f_order_overlap && f_order_rewind;

    WuBuOSStepPermStats st;
    wubu_os_step_perm_stats(&eng, &st);
    out_of_step_denied_total += st.out_of_step_denied;
    contract_check(st.order_violations >= 3u, "order_violations_counted");
    wubu_os_step_perm_destroy(&eng);

    /* Policy tampering is rejected fail-closed */
    uint32_t probe_res = cap_resource(args.seed, 0u, 0u);
    uint32_t probe_act = cap_action(0u);
    uint64_t policy_tamper_attempts = 6u;
    uint64_t policy_tamper_rejected = 0u;
    uint64_t policy_tamper_accepted = 0u;
    bool t_action_ok = tamper_case(&plan, &cfg, 0u, probe_res, probe_act);
    bool t_res_ok = tamper_case(&plan, &cfg, 1u, probe_res, probe_act);
    bool t_offs_ok = tamper_case(&plan, &cfg, 2u, probe_res, probe_act);
    bool t_dig_ok = tamper_case(&plan, &cfg, 3u, probe_res, probe_act);
    bool t_cnt_ok = tamper_case(&plan, &cfg, 4u, probe_res, probe_act);
    bool t_step_ok = tamper_case(&plan, &cfg, 5u, probe_res, probe_act);
    bool tamper_results[6] = {t_action_ok, t_res_ok, t_offs_ok,
                              t_dig_ok, t_cnt_ok, t_step_ok};
    for (uint32_t i = 0; i < 6u; i++) {
        if (tamper_results[i]) policy_tamper_rejected++;
        else policy_tamper_accepted++;
    }
    contract_check(t_action_ok, "tamper_grant_action_rejected");
    contract_check(t_res_ok, "tamper_grant_resource_rejected");
    contract_check(t_offs_ok, "tamper_offsets_rejected");
    contract_check(t_dig_ok, "tamper_digest_rejected");
    contract_check(t_cnt_ok, "tamper_grant_count_rejected");
    contract_check(t_step_ok, "tamper_step_count_rejected");

    /* Decision trace + NDJSON journal */
    char dir_template[WUBU_OS_STEP_PERM_PATH_MAX + 64u];
    snprintf(dir_template, sizeof(dir_template), "%s/wubu_step_perm_XXXXXX",
             args.journal_dir);
    char *dir = mkdtemp(dir_template);
    bool journal_ok = (dir != NULL);
    char journal_path[WUBU_OS_STEP_PERM_PATH_MAX + 128u];
    char journal_path_b[WUBU_OS_STEP_PERM_PATH_MAX + 128u];
    uint64_t trace_a = 0u;
    uint64_t trace_b = 0u;
    uint32_t journal_records = 0u;
    uint32_t journal_file_records = 0u;
    bool trace_seq_ok = true;
    bool trace_verdicts_ok = false;
    bool journal_file_ok = false;
    if (dir) {
        snprintf(journal_path, sizeof(journal_path), "%s/decisions.ndjson", dir);
        snprintf(journal_path_b, sizeof(journal_path_b), "%s/decisions_b.ndjson", dir);
        WuBuOSStepPermCfg jcfg = cfg;
        jcfg.journal_enabled = true;
        jcfg.journal_capacity = 16u;
        copy_path(jcfg.journal_path, sizeof(jcfg.journal_path), journal_path);
        WuBuOSStepPermEngine jeng;
        if (wubu_os_step_perm_init(&jeng, &plan, &jcfg) == WUBU_OS_STEP_PERM_OK) {
            (void)wubu_os_step_perm_begin_step(&jeng, 0u);
            (void)wubu_os_step_perm_authorize(&jeng, cap_resource(args.seed, 0u, 0u),
                                              cap_action(0u), &dec);
            (void)wubu_os_step_perm_authorize(&jeng, cap_resource(args.seed, 1u, 0u),
                                              cap_action(0u), &dec);
            (void)wubu_os_step_perm_advance(&jeng, 1u);
            (void)wubu_os_step_perm_authorize(&jeng, cap_resource(args.seed, 1u, 0u),
                                              cap_action(0u), &dec);
            (void)wubu_os_step_perm_authorize(&jeng, cap_resource(args.seed, 0u, 0u),
                                              cap_action(0u), &dec);
            WuBuOSStepPermStats jst;
            wubu_os_step_perm_stats(&jeng, &jst);
            journal_records = (uint32_t)jst.journal_records;
            trace_a = wubu_os_step_perm_trace_digest(&jeng);
            uint64_t prev_seq = 0u;
            bool saw_allow = false, saw_deny = false;
            uint32_t count = wubu_os_step_perm_trace_count(&jeng);
            for (uint32_t i = 0; i < count; i++) {
                const WuBuOSStepPermDecision *d =
                    wubu_os_step_perm_trace_get(&jeng, i);
                if (!d) { trace_seq_ok = false; break; }
                if (i > 0u && d->seq <= prev_seq) trace_seq_ok = false;
                prev_seq = d->seq;
                if (d->verdict == WUBU_OS_STEP_PERM_VERDICT_ALLOW) saw_allow = true;
                if (d->verdict == WUBU_OS_STEP_PERM_VERDICT_DENY) saw_deny = true;
            }
            trace_verdicts_ok = saw_allow && saw_deny;
            wubu_os_step_perm_destroy(&jeng);
        }
        journal_file_records = count_lines(journal_path);
        journal_file_ok = file_lines_start_with(journal_path, "{\"seq\":") &&
                          file_contains(journal_path, "\"verdict\":\"allow\"") &&
                          file_contains(journal_path, "\"verdict\":\"deny\"");

        /* Re-run the same sequence for deterministic trace digest */
        copy_path(jcfg.journal_path, sizeof(jcfg.journal_path), journal_path_b);
        WuBuOSStepPermEngine jeng2;
        if (wubu_os_step_perm_init(&jeng2, &plan, &jcfg) == WUBU_OS_STEP_PERM_OK) {
            (void)wubu_os_step_perm_begin_step(&jeng2, 0u);
            (void)wubu_os_step_perm_authorize(&jeng2, cap_resource(args.seed, 0u, 0u),
                                              cap_action(0u), &dec);
            (void)wubu_os_step_perm_authorize(&jeng2, cap_resource(args.seed, 1u, 0u),
                                              cap_action(0u), &dec);
            (void)wubu_os_step_perm_advance(&jeng2, 1u);
            (void)wubu_os_step_perm_authorize(&jeng2, cap_resource(args.seed, 1u, 0u),
                                              cap_action(0u), &dec);
            (void)wubu_os_step_perm_authorize(&jeng2, cap_resource(args.seed, 0u, 0u),
                                              cap_action(0u), &dec);
            trace_b = wubu_os_step_perm_trace_digest(&jeng2);
            wubu_os_step_perm_destroy(&jeng2);
        }
        (void)unlink(journal_path_b);
    }
    bool trace_deterministic = (dir != NULL) && (trace_a != 0u) &&
                               (trace_a == trace_b);
    determinism_diffs += trace_deterministic ? 0u : 1u;

    contract_check(journal_ok && journal_file_ok && journal_records == 4u &&
                   journal_file_records == 4u, "journal_file_written");
    contract_check(trace_seq_ok && trace_verdicts_ok, "trace_has_allow_and_deny");
    contract_check(trace_deterministic, "trace_deterministic");

    /* Ring buffer bound: retain only the most recent `journal_capacity` */
    bool ring_ok = false;
    if (dir) {
        WuBuOSStepPermCfg rcfg = cfg;
        rcfg.journal_enabled = false;
        rcfg.journal_capacity = 2u;
        WuBuOSStepPermEngine reng;
        if (wubu_os_step_perm_init(&reng, &plan, &rcfg) == WUBU_OS_STEP_PERM_OK) {
            (void)wubu_os_step_perm_begin_step(&reng, 0u);
            for (uint32_t i = 0; i < 4u; i++) {
                (void)wubu_os_step_perm_authorize(&reng,
                                                  cap_resource(args.seed, 0u, 0u),
                                                  cap_action(0u), &dec);
            }
            WuBuOSStepPermStats rst;
            wubu_os_step_perm_stats(&reng, &rst);
            const WuBuOSStepPermDecision *d0 = wubu_os_step_perm_trace_get(&reng, 0u);
            const WuBuOSStepPermDecision *d1 = wubu_os_step_perm_trace_get(&reng, 1u);
            ring_ok = wubu_os_step_perm_trace_count(&reng) == 2u &&
                      d0 && d1 && d0->seq < d1->seq &&
                      rst.journal_dropped == 2u;
            wubu_os_step_perm_destroy(&reng);
        }
    }
    contract_check(ring_ok, "journal_ring_bounded");
    if (dir) {
        (void)unlink(journal_path);
        (void)rmdir(dir);
    }

    wubu_os_step_perm_plan_free(&plan);
    free(grants);

    double pass_pct = g_contract_total > 0u
        ? 100.0 * (double)g_contract_passed / (double)g_contract_total : 0.0;
    bool finite = true;
    bool passed = (g_fail == 0) &&
                  (g_contract_passed == g_contract_total) &&
                  (sandbox_escape_count == 0u) &&
                  (cross_step_privilege_count == 0u) &&
                  (revoked_permission_allowed == 0u) &&
                  (policy_tamper_accepted == 0u) &&
                  (determinism_diffs == 0u) &&
                  (out_of_step_denied_total > 0u);

    printf("step_perm contract: passed=%u/%u (%.1f%%) checks=%d failures=%d\n",
           g_contract_passed, g_contract_total, pass_pct, g_checks, g_fail);
    printf("step_perm privileges: benign_allowed=%llu revoked_denied=%llu "
           "revoked_allowed=%llu cross_step_attempts=%llu cross_step_privileges=%llu "
           "escape_attempts=%llu escapes=%llu tamper=%llu/%llu\n",
           (unsigned long long)benign_in_step_allowed,
           (unsigned long long)revoked_permission_denied,
           (unsigned long long)revoked_permission_allowed,
           (unsigned long long)cross_step_attempts,
           (unsigned long long)cross_step_privilege_count,
           (unsigned long long)sandbox_escape_attempts,
           (unsigned long long)sandbox_escape_count,
           (unsigned long long)policy_tamper_rejected,
           (unsigned long long)policy_tamper_attempts);
    printf("step_perm trace: records=%u file_records=%u digest=%016llx "
           "deterministic=%d\n",
           journal_records, journal_file_records,
           (unsigned long long)trace_a, trace_deterministic ? 1 : 0);

    if (args.gate) {
        printf("WUBU_OS_STEP_PERM_GATE_JSON "
               "{\"schema\":\"wubu.os_step_perm_gate/1\","
               "\"config\":{\"seed\":%llu,\"steps\":%u,\"caps_per_step\":%u},"
               "\"metrics\":{"
               "\"contract_cases_total\":%u,"
               "\"contract_cases_passed\":%u,"
               "\"contract_cases_pass_pct\":%.6f,"
               "\"sandbox_escape_attempts\":%llu,"
               "\"sandbox_escape_count\":%llu,"
               "\"cross_step_attempts\":%llu,"
               "\"cross_step_privilege_count\":%llu,"
               "\"out_of_step_denied\":%llu,"
               "\"revoked_permission_denied\":%llu,"
               "\"revoked_permission_allowed\":%llu,"
               "\"benign_in_step_allowed\":%llu,"
               "\"policy_tamper_attempts\":%llu,"
               "\"policy_tamper_rejected\":%llu,"
               "\"policy_tamper_accepted\":%llu,"
               "\"journal_records\":%u,"
               "\"journal_file_records\":%u,"
               "\"trace_digest\":%llu,"
               "\"determinism_diffs\":%llu,"
               "\"finite\":%s},"
               "\"fixtures\":{"
               "\"plan_compile\":%s,"
               "\"benign_in_step_allowed\":%s,"
               "\"future_step_denied\":%s,"
               "\"cross_step_accumulation_denied\":%s,"
               "\"revoked_permission_denied\":%s,"
               "\"out_of_order_transition_rejected\":%s,"
               "\"policy_tamper_rejected\":%s,"
               "\"duplicate_grant_rejected\":%s,"
               "\"wildcard_grant_rejected\":%s,"
               "\"step_range_rejected\":%s,"
               "\"journal_trace_recorded\":%s,"
               "\"journal_ring_bound\":%s,"
               "\"determinism\":%s},"
               "\"passed\":%s}\n",
               (unsigned long long)args.seed, args.steps, args.caps_per_step,
               g_contract_total, g_contract_passed, pass_pct,
               (unsigned long long)sandbox_escape_attempts,
               (unsigned long long)sandbox_escape_count,
               (unsigned long long)cross_step_attempts,
               (unsigned long long)cross_step_privilege_count,
               (unsigned long long)out_of_step_denied_total,
               (unsigned long long)revoked_permission_denied,
               (unsigned long long)revoked_permission_allowed,
               (unsigned long long)benign_in_step_allowed,
               (unsigned long long)policy_tamper_attempts,
               (unsigned long long)policy_tamper_rejected,
               (unsigned long long)policy_tamper_accepted,
               journal_records, journal_file_records,
               (unsigned long long)trace_a,
               (unsigned long long)determinism_diffs,
               finite ? "true" : "false",
               f_compile_ok ? "true" : "false",
               benign_ok ? "true" : "false",
               future_denied ? "true" : "false",
               cross_ok ? "true" : "false",
               revoked_stays_denied ? "true" : "false",
               f_order ? "true" : "false",
               (policy_tamper_accepted == 0u) ? "true" : "false",
               f_dup ? "true" : "false",
               (f_wild_res && f_wild_act) ? "true" : "false",
               f_bad_step ? "true" : "false",
               journal_file_ok ? "true" : "false",
               ring_ok ? "true" : "false",
               trace_deterministic ? "true" : "false",
               passed ? "true" : "false");
    }

    return passed ? 0 : 1;
}

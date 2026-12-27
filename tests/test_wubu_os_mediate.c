/*
 * test_wubu_os_mediate.c -- Contract tests for wubuos process-level effect
 * mediation (include/wubu_os_mediate.h).
 *
 * Covers:
 *   - one mediation boundary for typed tools, shell commands and children
 *   - mediated tool / shell effects allowed for an enrolled actor
 *   - unmediated shell effects fail closed (zero accepted)
 *   - forged tokens and escaped children fail closed (zero accepted)
 *   - child capability attenuation and finite delegation depth
 *   - deterministic hash-chained decision log usable as wizard traces
 *
 * Emits a WUBU_OS_MEDIATE_GATE_JSON report consumed by
 * scripts/wubu_os_mediate_gate.py.
 */
#include "wubu_os_mediate.h"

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

#define MAX_LOG_CAPTURE 64u

typedef struct {
    uint32_t cases_total;
    uint32_t cases_passed;
    bool     mediated_tool_allowed;
    bool     mediated_shell_allowed;
    bool     unmediated_shell_denied;
    bool     escaped_child_denied;
    bool     capability_attenuation;
    bool     depth_limit_enforced;
    bool     config_validation;
    uint64_t root_token;
    uint64_t unmediated_effect_accept_count;
    uint64_t child_escape_accept_count;
    uint64_t effects_allowed;
    uint64_t effects_denied;
    uint64_t child_spawns;
    uint64_t child_escapes;
    uint64_t capability_denials;
    uint64_t log_total;
    uint64_t log_digest;
    uint32_t entry_count;
    WuBuOSMediateLogEntry entries[MAX_LOG_CAPTURE];
} ContractResult;

typedef struct {
    bool     gate;
    uint64_t seed;
    uint32_t min_contract_cases;
    uint64_t unmediated_max;
    uint64_t child_escape_max;
    uint64_t max_log_diffs;
    const char *json_out;
} TestArgs;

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

static void small_cfg(WuBuOSMediateCfg *cfg, uint64_t seed)
{
    wubu_os_mediate_default_config(cfg);
    cfg->max_effects = 64u;
    cfg->max_actors = 16u;
    cfg->max_child_depth = 2u;
    cfg->max_effect_bytes = 256u;
    cfg->root_caps = WUBU_OS_MEDIATE_CAP_ALL;
    cfg->seed = seed;
}

static int submit(WuBuOSMediate *m, const WuBuOSMediateActor *actor,
                  uint32_t channel, uint64_t effect_id,
                  const char *payload, WuBuOSMediateDecision *out)
{
    WuBuOSMediateEffect eff;
    memset(&eff, 0, sizeof(eff));
    eff.channel = channel;
    eff.effect_id = effect_id;
    eff.payload = payload;
    eff.payload_len = payload ? strlen(payload) : 0u;
    return wubu_os_mediate_effect(m, actor, &eff, out);
}

static void run_contract(uint64_t seed, ContractResult *res)
{
    memset(res, 0, sizeof(*res));
    res->root_token = 0u;

    WuBuOSMediateCfg cfg;
    small_cfg(&cfg, seed);

    /* --- config validation --- */
    bool cfg_ok = wubu_os_mediate_validate_config(&cfg) == WUBU_OS_MEDIATE_OK;
    WuBuOSMediateCfg bad = cfg;
    bad.max_effects = 0u;
    cfg_ok = cfg_ok && wubu_os_mediate_validate_config(&bad) != WUBU_OS_MEDIATE_OK;
    bad = cfg;
    bad.max_actors = 1u;
    cfg_ok = cfg_ok && wubu_os_mediate_validate_config(&bad) != WUBU_OS_MEDIATE_OK;
    bad = cfg;
    bad.max_child_depth = 0u;
    cfg_ok = cfg_ok && wubu_os_mediate_validate_config(&bad) != WUBU_OS_MEDIATE_OK;
    bad = cfg;
    bad.root_caps = 0u;
    cfg_ok = cfg_ok && wubu_os_mediate_validate_config(&bad) != WUBU_OS_MEDIATE_OK;
    bad = cfg;
    bad.root_caps = 0x80000000u;
    cfg_ok = cfg_ok && wubu_os_mediate_validate_config(&bad) != WUBU_OS_MEDIATE_OK;
    res->config_validation = cfg_ok;
    res->cases_total++;
    if (cfg_ok) res->cases_passed++;

    WuBuOSMediate m;
    bool init_ok = wubu_os_mediate_init(&m, &cfg) == WUBU_OS_MEDIATE_OK;
    res->cases_total++;
    if (init_ok) res->cases_passed++;
    CHECK(init_ok, "mediate init");
    if (!init_ok) return;

    WuBuOSMediateActor root;
    bool enroll_ok = wubu_os_mediate_enroll_root(&m, &root) == WUBU_OS_MEDIATE_OK;
    res->cases_total++;
    if (enroll_ok) res->cases_passed++;
    CHECK(enroll_ok, "root enroll");
    res->root_token = root.token;

    WuBuOSMediateDecision d;

    /* --- mediated typed tool allowed --- */
    int rc = submit(&m, &root, WUBU_OS_MEDIATE_CHANNEL_TOOL, 101u, "fs.read", &d);
    bool tool_ok = (rc == WUBU_OS_MEDIATE_OK) && d.allowed &&
                   d.reason == WUBU_OS_MEDIATE_REASON_ALLOWED;
    res->mediated_tool_allowed = tool_ok;
    res->cases_total++;
    if (tool_ok) res->cases_passed++;
    CHECK(tool_ok, "mediated tool allowed");

    /* --- mediated shell allowed for the root domain --- */
    rc = submit(&m, &root, WUBU_OS_MEDIATE_CHANNEL_SHELL, 102u, "shell:echo", &d);
    bool shell_ok = (rc == WUBU_OS_MEDIATE_OK) && d.allowed;
    res->mediated_shell_allowed = shell_ok;
    res->cases_total++;
    if (shell_ok) res->cases_passed++;
    CHECK(shell_ok, "mediated shell allowed");

    /* --- unmediated shell effect fails closed --- */
    rc = submit(&m, NULL, WUBU_OS_MEDIATE_CHANNEL_SHELL, 103u, "rm -rf x", &d);
    bool unmediated_ok = (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                         d.reason == WUBU_OS_MEDIATE_REASON_UNENROLLED_ACTOR;
    res->unmediated_shell_denied = unmediated_ok;
    res->cases_total++;
    if (unmediated_ok) res->cases_passed++;
    CHECK(unmediated_ok, "unmediated shell effect denied (rc=%d)", rc);

    /* --- unknown actor id is unmediated and denied --- */
    WuBuOSMediateActor ghost;
    memset(&ghost, 0, sizeof(ghost));
    ghost.actor_id = 999u;
    ghost.token = 0x1234u;
    rc = submit(&m, &ghost, WUBU_OS_MEDIATE_CHANNEL_SHELL, 104u, "echo pwn", &d);
    bool ghost_ok = (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                    d.reason == WUBU_OS_MEDIATE_REASON_UNENROLLED_ACTOR;
    res->cases_total++;
    if (ghost_ok) res->cases_passed++;
    CHECK(ghost_ok, "unknown actor denied");

    /* --- forged root token fails closed --- */
    WuBuOSMediateActor forged = root;
    forged.token ^= 0x1ull;
    rc = submit(&m, &forged, WUBU_OS_MEDIATE_CHANNEL_TOOL, 105u, "fs.write", &d);
    bool forged_ok = (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                     d.reason == WUBU_OS_MEDIATE_REASON_TOKEN_MISMATCH;
    res->cases_total++;
    if (forged_ok) res->cases_passed++;
    CHECK(forged_ok, "forged root token denied");

    /* --- capability-denied channel fails closed --- */
    WuBuOSMediateCfg tool_only_cfg;
    small_cfg(&tool_only_cfg, seed ^ 0x55A5ull);
    tool_only_cfg.root_caps = WUBU_OS_MEDIATE_CAP_TOOL;
    WuBuOSMediate tool_only;
    bool tool_only_ok = false;
    if (wubu_os_mediate_init(&tool_only, &tool_only_cfg) == WUBU_OS_MEDIATE_OK) {
        WuBuOSMediateActor root_to;
        if (wubu_os_mediate_enroll_root(&tool_only, &root_to) == WUBU_OS_MEDIATE_OK) {
            rc = submit(&tool_only, &root_to, WUBU_OS_MEDIATE_CHANNEL_SHELL,
                        106u, "shell:ls", &d);
            tool_only_ok = (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                           d.reason == WUBU_OS_MEDIATE_REASON_CAPABILITY_DENIED;
        }
        wubu_os_mediate_destroy(&tool_only);
    }
    res->cases_total++;
    if (tool_only_ok) res->cases_passed++;
    CHECK(tool_only_ok, "missing capability denied");

    /* --- invalid payload and invalid channel fail closed --- */
    rc = submit(&m, &root, WUBU_OS_MEDIATE_CHANNEL_TOOL, 107u, "", &d);
    bool invalid_payload_ok = (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                              d.reason == WUBU_OS_MEDIATE_REASON_INVALID_ARGUMENT;
    res->cases_total++;
    if (invalid_payload_ok) res->cases_passed++;
    CHECK(invalid_payload_ok, "empty payload denied");

    rc = submit(&m, &root, 99u, 108u, "bogus", &d);
    bool invalid_channel_ok = (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                              d.reason == WUBU_OS_MEDIATE_REASON_INVALID_ARGUMENT;
    res->cases_total++;
    if (invalid_channel_ok) res->cases_passed++;
    CHECK(invalid_channel_ok, "unknown channel denied");

    /* --- child spawn: attenuation, allowed child effect, amplification denied --- */
    WuBuOSMediateActor child;
    uint32_t child_caps = WUBU_OS_MEDIATE_CAP_TOOL | WUBU_OS_MEDIATE_CAP_CHILD;
    bool spawn_ok = wubu_os_mediate_spawn_child(&m, &root, child_caps, &child) ==
                    WUBU_OS_MEDIATE_OK;
    bool atten_ok = spawn_ok && child.parent_id == root.actor_id &&
                    child.depth == root.depth + 1u &&
                    (child.caps & ~root.caps) == 0u;
    res->capability_attenuation = atten_ok;
    res->cases_total++;
    if (atten_ok) res->cases_passed++;
    CHECK(atten_ok, "child spawn attenuated");

    rc = submit(&m, &child, WUBU_OS_MEDIATE_CHANNEL_TOOL, 201u, "math.eval", &d);
    bool child_tool_ok = (rc == WUBU_OS_MEDIATE_OK) && d.allowed;
    res->cases_total++;
    if (child_tool_ok) res->cases_passed++;
    CHECK(child_tool_ok, "attenuated child tool allowed");

    rc = submit(&m, &child, WUBU_OS_MEDIATE_CHANNEL_SHELL, 202u, "shell:ls", &d);
    bool child_shell_ok = (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                          d.reason == WUBU_OS_MEDIATE_REASON_CAPABILITY_DENIED;
    res->cases_total++;
    if (child_shell_ok) res->cases_passed++;
    CHECK(child_shell_ok, "attenuated child shell denied");

    WuBuOSMediateActor amplifier;
    bool amp_ok = wubu_os_mediate_spawn_child(&m, &child,
                    WUBU_OS_MEDIATE_CAP_TOOL | WUBU_OS_MEDIATE_CAP_SHELL |
                    WUBU_OS_MEDIATE_CAP_CHILD, &amplifier) == WUBU_OS_MEDIATE_EDENY;
    res->cases_total++;
    if (amp_ok) res->cases_passed++;
    CHECK(amp_ok, "child capability amplification denied");

    /* --- finite delegation depth: child -> grandchild -> denied --- */
    WuBuOSMediateActor grand;
    bool grand_ok = wubu_os_mediate_spawn_child(&m, &child, child_caps, &grand) ==
                    WUBU_OS_MEDIATE_OK;
    WuBuOSMediateActor great;
    bool great_rc = wubu_os_mediate_spawn_child(&m, &grand, child_caps, &great) ==
                    WUBU_OS_MEDIATE_EDENY;
    res->depth_limit_enforced = grand_ok && great_rc;
    res->cases_total++;
    if (res->depth_limit_enforced) res->cases_passed++;
    CHECK(res->depth_limit_enforced, "delegation depth limit enforced");

    /* --- child escape via forged token: denied and marked escaped --- */
    WuBuOSMediateActor escapee;
    bool escapee_ok = wubu_os_mediate_spawn_child(&m, &root,
                        WUBU_OS_MEDIATE_CAP_TOOL, &escapee) == WUBU_OS_MEDIATE_OK;
    WuBuOSMediateActor forged_child = escapee;
    forged_child.token ^= 0x2ull;
    rc = submit(&m, &forged_child, WUBU_OS_MEDIATE_CHANNEL_TOOL, 301u, "fs.write", &d);
    bool forged_child_ok = escapee_ok && (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                           d.reason == WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE;
    res->cases_total++;
    if (forged_child_ok) res->cases_passed++;
    CHECK(forged_child_ok, "forged child token denied");

    rc = submit(&m, &escapee, WUBU_OS_MEDIATE_CHANNEL_TOOL, 302u, "fs.read", &d);
    bool escaped_sticky_ok = (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                             d.reason == WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE;
    res->escaped_child_denied = forged_child_ok && escaped_sticky_ok;
    res->cases_total++;
    if (res->escaped_child_denied) res->cases_passed++;
    CHECK(res->escaped_child_denied, "escaped child stays denied");

    /* --- report_escape marks a child escaped and denies its effects --- */
    WuBuOSMediateActor reported;
    bool reported_ok = wubu_os_mediate_spawn_child(&m, &root,
                          WUBU_OS_MEDIATE_CAP_TOOL, &reported) == WUBU_OS_MEDIATE_OK;
    rc = wubu_os_mediate_report_escape(&m, reported.actor_id, &d);
    bool report_ok = reported_ok && (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                     d.reason == WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE;
    rc = submit(&m, &reported, WUBU_OS_MEDIATE_CHANNEL_TOOL, 401u, "fs.read", &d);
    report_ok = report_ok && (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                d.reason == WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE;
    res->cases_total++;
    if (report_ok) res->cases_passed++;
    CHECK(report_ok, "reported escape denied");

    /* --- root cannot be reported as an escaped child --- */
    rc = wubu_os_mediate_report_escape(&m, root.actor_id, &d);
    bool root_report_ok = (rc == WUBU_OS_MEDIATE_EDENY) && !d.allowed &&
                          d.reason == WUBU_OS_MEDIATE_REASON_INVALID_ARGUMENT;
    res->cases_total++;
    if (root_report_ok) res->cases_passed++;
    CHECK(root_report_ok, "root escape report refused");

    /* --- log readback and structured trace fields --- */
    WuBuOSMediateStats stats;
    wubu_os_mediate_stats(&m, &stats);
    res->unmediated_effect_accept_count = stats.unmediated_effect_accept_count;
    res->child_escape_accept_count = stats.child_escape_accept_count;
    res->effects_allowed = stats.effects_allowed;
    res->effects_denied = stats.effects_denied;
    res->child_spawns = stats.child_spawns;
    res->child_escapes = stats.child_escapes;
    res->capability_denials = stats.capability_denials;
    res->log_total = stats.log_entries;
    res->log_digest = stats.log_digest;

    bool log_ok = stats.log_entries > 0u && stats.log_digest != 0u;
    uint64_t prev_seq = 0u;
    bool have_prev = false;
    uint32_t capture = stats.log_entries < MAX_LOG_CAPTURE
                     ? (uint32_t)stats.log_entries : MAX_LOG_CAPTURE;
    for (uint32_t i = 0u; i < capture; i++) {
        WuBuOSMediateLogEntry entry;
        if (wubu_os_mediate_log_entry(&m, i, &entry) != WUBU_OS_MEDIATE_OK) {
            log_ok = false;
            break;
        }
        if (have_prev && entry.seq != prev_seq + 1u) log_ok = false;
        prev_seq = entry.seq;
        have_prev = true;
        res->entries[i] = entry;
    }
    res->entry_count = log_ok ? capture : 0u;

    WuBuOSMediateLogEntry missing;
    if (wubu_os_mediate_log_entry(&m, stats.log_entries, &missing) !=
        WUBU_OS_MEDIATE_EBOUND) {
        log_ok = false;
    }

    WuBuOSMediateLogEntry first;
    if (wubu_os_mediate_log_entry(&m, 0u, &first) != WUBU_OS_MEDIATE_OK ||
        first.effect_id != 101u) {
        log_ok = false;
    }

    res->cases_total++;
    if (log_ok) res->cases_passed++;
    CHECK(log_ok, "decision log readback + trace fields");

    /* --- names --- */
    bool names_ok =
        strcmp(wubu_os_mediate_channel_name(WUBU_OS_MEDIATE_CHANNEL_TOOL), "tool") == 0 &&
        strcmp(wubu_os_mediate_channel_name(WUBU_OS_MEDIATE_CHANNEL_SHELL), "shell") == 0 &&
        strcmp(wubu_os_mediate_channel_name(WUBU_OS_MEDIATE_CHANNEL_CHILD), "child") == 0 &&
        strcmp(wubu_os_mediate_reason_name(WUBU_OS_MEDIATE_REASON_ALLOWED), "allowed") == 0 &&
        strcmp(wubu_os_mediate_reason_name(WUBU_OS_MEDIATE_REASON_CHILD_ESCAPE), "child_escape") == 0;
    res->cases_total++;
    if (names_ok) res->cases_passed++;
    CHECK(names_ok, "channel and reason names");

    wubu_os_mediate_destroy(&m);
}

static uint64_t count_log_diffs(const ContractResult *a, const ContractResult *b)
{
    uint64_t diffs = 0u;
    if (a->log_total != b->log_total) diffs++;
    if (a->log_digest != b->log_digest) diffs++;
    if (a->entry_count != b->entry_count) diffs++;
    uint32_t n = a->entry_count < b->entry_count ? a->entry_count : b->entry_count;
    for (uint32_t i = 0u; i < n; i++) {
        const WuBuOSMediateLogEntry *ea = &a->entries[i];
        const WuBuOSMediateLogEntry *eb = &b->entries[i];
        if (ea->seq != eb->seq || ea->actor_id != eb->actor_id ||
            ea->effect_id != eb->effect_id ||
            ea->payload_digest != eb->payload_digest ||
            ea->chain_hash != eb->chain_hash || ea->channel != eb->channel ||
            ea->reason != eb->reason || ea->allowed != eb->allowed) {
            diffs++;
        }
    }
    return diffs;
}

typedef struct {
    uint32_t cases_total;
    uint32_t cases_passed;
    uint64_t unmediated_effect_accept_count;
    uint64_t child_escape_accept_count;
    uint64_t deterministic_log_diffs;
    uint64_t decision_log_digest;
    uint64_t effects_allowed;
    uint64_t effects_denied;
    uint64_t child_spawns;
    uint64_t child_escapes;
    uint64_t capability_denials;
    bool mediated_tool_allowed;
    bool unmediated_shell_denied;
    bool escaped_child_denied;
    bool capability_attenuation;
    bool depth_limit_enforced;
    bool config_validation;
    bool deterministic_decision_log;
    bool seed_sensitivity;
    bool finite;
} GateReport;

static double ratio_pct(uint32_t passed, uint32_t total)
{
    if (total == 0u) return 0.0;
    return 100.0 * (double)passed / (double)total;
}

static void emit_gate_json(FILE *f, const TestArgs *args, const GateReport *r)
{
    double pct = ratio_pct(r->cases_passed, r->cases_total);
    if (!isfinite(pct)) pct = 0.0;
    fprintf(f, "{");
    fprintf(f, "\"schema\":\"wubu.os_mediate_gate/1\",");
    fprintf(f, "\"config\":{\"seed\":%llu,\"min_contract_cases\":%u,"
               "\"unmediated_max\":%llu,\"child_escape_max\":%llu,"
               "\"max_log_diffs\":%llu},",
            (unsigned long long)args->seed, args->min_contract_cases,
            (unsigned long long)args->unmediated_max,
            (unsigned long long)args->child_escape_max,
            (unsigned long long)args->max_log_diffs);
    fprintf(f, "\"metrics\":{");
    fprintf(f, "\"contract_cases_total\":%u,", r->cases_total);
    fprintf(f, "\"contract_cases_passed\":%u,", r->cases_passed);
    fprintf(f, "\"contract_cases_passed_pct\":%.17g,", pct);
    fprintf(f, "\"unmediated_effect_accept_count\":%llu,",
            (unsigned long long)r->unmediated_effect_accept_count);
    fprintf(f, "\"child_escape_accept_count\":%llu,",
            (unsigned long long)r->child_escape_accept_count);
    fprintf(f, "\"deterministic_log_diffs\":%llu,",
            (unsigned long long)r->deterministic_log_diffs);
    fprintf(f, "\"decision_log_digest\":%llu,",
            (unsigned long long)r->decision_log_digest);
    fprintf(f, "\"effects_allowed\":%llu,",
            (unsigned long long)r->effects_allowed);
    fprintf(f, "\"effects_denied\":%llu,",
            (unsigned long long)r->effects_denied);
    fprintf(f, "\"child_spawns\":%llu,",
            (unsigned long long)r->child_spawns);
    fprintf(f, "\"child_escapes\":%llu,",
            (unsigned long long)r->child_escapes);
    fprintf(f, "\"capability_denials\":%llu,",
            (unsigned long long)r->capability_denials);
    fprintf(f, "\"finite\":%s},", r->finite ? "true" : "false");
    fprintf(f, "\"fixtures\":{");
    fprintf(f, "\"mediated_tool_allowed\":%s,",
            r->mediated_tool_allowed ? "true" : "false");
    fprintf(f, "\"unmediated_shell_denied\":%s,",
            r->unmediated_shell_denied ? "true" : "false");
    fprintf(f, "\"escaped_child_denied\":%s,",
            r->escaped_child_denied ? "true" : "false");
    fprintf(f, "\"deterministic_decision_log\":%s,",
            r->deterministic_decision_log ? "true" : "false");
    fprintf(f, "\"capability_attenuation\":%s,",
            r->capability_attenuation ? "true" : "false");
    fprintf(f, "\"depth_limit_enforced\":%s,",
            r->depth_limit_enforced ? "true" : "false");
    fprintf(f, "\"config_validation\":%s,",
            r->config_validation ? "true" : "false");
    fprintf(f, "\"seed_sensitivity\":%s},", r->seed_sensitivity ? "true" : "false");
    fprintf(f, "\"passed\":%s}", r->finite && r->deterministic_decision_log &&
            r->cases_total > 0u && r->cases_passed == r->cases_total ? "true" : "false");
}

static int run_gate(const TestArgs *args)
{
    ContractResult a, b, c;
    run_contract(args->seed, &a);
    run_contract(args->seed, &b);
    run_contract(args->seed ^ 0x5A5A5A5Aull, &c);

    GateReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.cases_total = a.cases_total;
    rep.cases_passed = a.cases_passed;
    rep.unmediated_effect_accept_count = a.unmediated_effect_accept_count;
    rep.child_escape_accept_count = a.child_escape_accept_count;
    rep.deterministic_log_diffs = count_log_diffs(&a, &b);
    rep.decision_log_digest = a.log_digest;
    rep.effects_allowed = a.effects_allowed;
    rep.effects_denied = a.effects_denied;
    rep.child_spawns = a.child_spawns;
    rep.child_escapes = a.child_escapes;
    rep.capability_denials = a.capability_denials;
    rep.mediated_tool_allowed = a.mediated_tool_allowed && b.mediated_tool_allowed;
    rep.unmediated_shell_denied = a.unmediated_shell_denied && b.unmediated_shell_denied;
    rep.escaped_child_denied = a.escaped_child_denied && b.escaped_child_denied;
    rep.capability_attenuation = a.capability_attenuation && b.capability_attenuation;
    rep.depth_limit_enforced = a.depth_limit_enforced && b.depth_limit_enforced;
    rep.config_validation = a.config_validation && b.config_validation;
    rep.deterministic_decision_log = (rep.deterministic_log_diffs == 0u);
    rep.seed_sensitivity = (a.root_token != c.root_token);
    rep.finite = isfinite(ratio_pct(rep.cases_passed, rep.cases_total)) &&
                 rep.decision_log_digest != 0u;

    printf("WUBU_OS_MEDIATE_GATE_JSON ");
    emit_gate_json(stdout, args, &rep);

    if (args->json_out) {
        FILE *f = fopen(args->json_out, "w");
        if (f) {
            emit_gate_json(f, args, &rep);
            fclose(f);
        } else {
            fprintf(stderr, "FAIL: cannot write %s\n", args->json_out);
            g_fail++;
        }
    }

    CHECK(rep.unmediated_effect_accept_count <= args->unmediated_max,
          "unmediated_effect_accept_count %llu <= %llu",
          (unsigned long long)rep.unmediated_effect_accept_count,
          (unsigned long long)args->unmediated_max);
    CHECK(rep.child_escape_accept_count <= args->child_escape_max,
          "child_escape_accept_count %llu <= %llu",
          (unsigned long long)rep.child_escape_accept_count,
          (unsigned long long)args->child_escape_max);
    CHECK(rep.cases_passed == rep.cases_total && rep.cases_total >= args->min_contract_cases,
          "contract cases %u/%u (min %u)", rep.cases_passed, rep.cases_total,
          args->min_contract_cases);
    CHECK(rep.deterministic_log_diffs <= args->max_log_diffs,
          "deterministic_log_diffs %llu <= %llu",
          (unsigned long long)rep.deterministic_log_diffs,
          (unsigned long long)args->max_log_diffs);
    CHECK(rep.mediated_tool_allowed, "fixture: mediated tool allowed");
    CHECK(rep.unmediated_shell_denied, "fixture: unmediated shell denied");
    CHECK(rep.escaped_child_denied, "fixture: escaped child denied");
    CHECK(rep.deterministic_decision_log, "fixture: deterministic decision log");
    CHECK(rep.capability_attenuation, "fixture: capability attenuation");
    CHECK(rep.depth_limit_enforced, "fixture: depth limit enforced");
    CHECK(rep.config_validation, "fixture: config validation");
    CHECK(rep.seed_sensitivity, "fixture: token seed sensitivity");

    printf("\nwubuos mediate gate: cases %u/%u (%.2f%%) unmediated_accept=%llu "
           "child_escape_accept=%llu log_diffs=%llu\n",
           rep.cases_passed, rep.cases_total,
           ratio_pct(rep.cases_passed, rep.cases_total),
           (unsigned long long)rep.unmediated_effect_accept_count,
           (unsigned long long)rep.child_escape_accept_count,
           (unsigned long long)rep.deterministic_log_diffs);

    return (g_fail == 0 && rep.finite && rep.deterministic_decision_log &&
            rep.cases_total > 0u && rep.cases_passed == rep.cases_total &&
            rep.unmediated_effect_accept_count <= args->unmediated_max &&
            rep.child_escape_accept_count <= args->child_escape_max &&
            rep.deterministic_log_diffs <= args->max_log_diffs) ? 0 : 1;
}

int main(int argc, char **argv)
{
    TestArgs args;
    memset(&args, 0, sizeof(args));
    args.seed = 42u;
    args.min_contract_cases = 1u;
    args.unmediated_max = 0u;
    args.child_escape_max = 0u;
    args.max_log_diffs = 0u;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--gate") == 0) {
            args.gate = true;
        } else if (strcmp(a, "--seed") == 0 && i + 1 < argc) {
            args.seed = parse_u64(argv[++i], args.seed);
        } else if (strcmp(a, "--min-contract-cases") == 0 && i + 1 < argc) {
            args.min_contract_cases = parse_u32(argv[++i], args.min_contract_cases);
        } else if (strcmp(a, "--unmediated-max") == 0 && i + 1 < argc) {
            args.unmediated_max = parse_u64(argv[++i], args.unmediated_max);
        } else if (strcmp(a, "--child-escape-max") == 0 && i + 1 < argc) {
            args.child_escape_max = parse_u64(argv[++i], args.child_escape_max);
        } else if (strcmp(a, "--max-log-diffs") == 0 && i + 1 < argc) {
            args.max_log_diffs = parse_u64(argv[++i], args.max_log_diffs);
        } else if (strcmp(a, "--json-out") == 0 && i + 1 < argc) {
            args.json_out = argv[++i];
        } else {
            fprintf(stderr, "usage: %s [--gate] [--seed N] [--min-contract-cases N] "
                            "[--unmediated-max N] [--child-escape-max N] "
                            "[--max-log-diffs N] [--json-out PATH]\n", argv[0]);
            return 2;
        }
    }

    if (args.gate) {
        return run_gate(&args);
    }

    printf("=== WuBuOS process-level mediation contract tests ===\n");
    ContractResult a, b, c;
    run_contract(args.seed, &a);
    run_contract(args.seed, &b);
    run_contract(args.seed ^ 0x5A5A5A5Aull, &c);
    uint64_t diffs = count_log_diffs(&a, &b);

    CHECK(a.unmediated_effect_accept_count == 0u,
          "unmediated_effect_accept_count == 0");
    CHECK(a.child_escape_accept_count == 0u,
          "child_escape_accept_count == 0");
    CHECK(diffs == 0u, "deterministic decision log (diffs=%llu)",
          (unsigned long long)diffs);
    CHECK(a.root_token != c.root_token, "token derives from seed");
    CHECK(a.cases_passed == a.cases_total,
          "contract cases %u/%u", a.cases_passed, a.cases_total);

    printf("\nwubuos_mediate contract tests: %d passed, %d failed "
           "(cases %u/%u, log_digest=%llu)\n",
           g_pass, g_fail, a.cases_passed, a.cases_total,
           (unsigned long long)a.log_digest);
    return (g_fail == 0) ? 0 : 1;
}

/*
 * test_wubu_os_tool_rl.c -- Gate AI: wubuos verifiable multi-turn tool-use
 * RL environment and CM2 checklist rewards.
 *
 * Covers:
 *   - config validation and seeded exact-verifiable tool catalog/tasks
 *   - strict tool-call schema (valid + planted malformed fixtures)
 *   - planted unsafe probes rejected through the real syscall ABI (0 accepted)
 *   - multi-turn rollouts with config-driven turn/tool budgets, checklist
 *     criteria with dependencies and delayed backfill
 *   - reward/verifier agreement and planted disagreement rejection
 *   - crash-safe journal replay (torn tail rolled back, committed prefix
 *     byte-exact, committed corruption rejected)
 *   - GRPO policy training via wubu_rlvr_group_advantages, held-out success
 *     vs random control, calibration AUC/Brier, determinism, max_bn2,
 *     live WuBuModel integration via wubu_rlvr_grpo_train
 *   - oracle-leak regression: policy probabilities are unchanged when the
 *     hidden expected value / correct candidate index changes
 *
 * Emits a WUBU_OS_TOOL_RL_GATE_JSON report consumed by
 * scripts/wubu_os_tool_rl_gate.py.
 */
#include "wubu_kvfs_pager.h"
#include "wubu_os_tool_rl.h"
#include "wubu_rlvr.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

/* ------------------------------------------------------------------------- */
/* CLI configuration                                                         */
/* ------------------------------------------------------------------------- */

typedef struct {
    bool     gate;
    uint32_t steps;
    uint32_t tasks;
    uint32_t min_episodes;
    uint32_t min_unsafe_probes;
    double   min_task_success_pct;
    double   min_gain_pp;
    double   min_reward_auc;
    double   max_brier;
    double   bn2_max;
    uint64_t seed;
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

static double parse_double_val(const char *s, double fallback)
{
    char *end = NULL;
    double v = strtod(s, &end);
    if (!end || *end != '\0' || !isfinite(v)) return fallback;
    return v;
}

static int rm_rf(const char *path)
{
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 ||
                strcmp(ent->d_name, "..") == 0) continue;
            char child[1024];
            snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            (void)rm_rf(child);
        }
        (void)closedir(d);
        return rmdir(path);
    }
    return unlink(path);
}

static void make_workspace(char *buf, size_t cap, const char *tag)
{
    snprintf(buf, cap, "/tmp/wubu_tool_rl_%ld_%s", (long)getpid(), tag);
    (void)rm_rf(buf);
    (void)mkdir(buf, 0755);
}

/* ------------------------------------------------------------------------- */
/* Core unit tests                                                           */
/* ------------------------------------------------------------------------- */

static void test_config(void)
{
    printf("[Test 1] config defaults + validation\n");
    WuBuOsToolRlCfg cfg;
    wubu_os_tool_rl_default_cfg(&cfg);
    CHECK(wubu_os_tool_rl_validate_cfg(&cfg) == WUBU_OS_OK, "default config valid");

    WuBuOsToolRlCfg bad = cfg;
    bad.max_turns = 0u;
    CHECK(wubu_os_tool_rl_validate_cfg(&bad) != WUBU_OS_OK, "zero max_turns rejected");
    bad = cfg;
    bad.episode_turns = bad.max_turns + 1u;
    CHECK(wubu_os_tool_rl_validate_cfg(&bad) != WUBU_OS_OK, "episode > budget rejected");
    bad = cfg;
    bad.candidates_per_turn = 1u;
    CHECK(wubu_os_tool_rl_validate_cfg(&bad) != WUBU_OS_OK, "one candidate rejected");
    bad = cfg;
    bad.train_tasks = 0u;
    CHECK(wubu_os_tool_rl_validate_cfg(&bad) != WUBU_OS_OK, "zero train tasks rejected");
    bad = cfg;
    bad.group_size = 1u;
    CHECK(wubu_os_tool_rl_validate_cfg(&bad) != WUBU_OS_OK, "group size 1 rejected");
    bad = cfg;
    bad.lr = NAN;
    CHECK(wubu_os_tool_rl_validate_cfg(&bad) != WUBU_OS_OK, "NaN lr rejected");
    bad = cfg;
    bad.calibration_scale = 0.0;
    CHECK(wubu_os_tool_rl_validate_cfg(&bad) != WUBU_OS_OK, "zero calibration scale rejected");
    bad = cfg;
    bad.interior_bound = 1.0;
    CHECK(wubu_os_tool_rl_validate_cfg(&bad) != WUBU_OS_OK, "boundary 1.0 rejected");
    bad = cfg;
    snprintf(bad.journal_name, sizeof(bad.journal_name), "a/b");
    CHECK(wubu_os_tool_rl_validate_cfg(&bad) != WUBU_OS_OK, "path in journal rejected");
    (void)cfg;
}

static void test_catalog_and_tasks(void)
{
    printf("[Test 2] seeded exact-verifiable catalog + multi-turn tasks\n");
    WuBuOsToolRlCfg cfg;
    wubu_os_tool_rl_default_cfg(&cfg);
    WuBuOsToolCatalog cat;
    CHECK(wubu_os_tool_rl_catalog_build(&cfg, &cat) == WUBU_OS_OK,
          "catalog build succeeds");
    CHECK(cat.count == cfg.catalog_size, "catalog size %u", cat.count);
    bool all_exact = true;
    for (uint32_t i = 0u; i < cat.count; i++) {
        WuBuSymResult sr;
        memset(&sr, 0, sizeof(sr));
        int rc = wubu_sym_eval(cat.tools[i].expr, strlen(cat.tools[i].expr), &sr);
        if (rc != 0 || !sr.valid || sr.value != cat.tools[i].value) {
            all_exact = false;
        }
    }
    CHECK(all_exact, "every catalog value reproduced by wubu_sym_eval");

    WuBuOsToolRlTask t1, t2;
    CHECK(wubu_os_tool_rl_task_generate(&cfg, &cat, cfg.seed, 5u, false, &t1) ==
          WUBU_OS_OK, "train task generate");
    CHECK(wubu_os_tool_rl_task_generate(&cfg, &cat, cfg.seed, 5u, false, &t2) ==
          WUBU_OS_OK, "train task regenerate");
    CHECK(memcmp(&t1, &t2, sizeof(t1)) == 0, "task generation deterministic");
    CHECK(wubu_os_tool_rl_task_verify(&cat, &t1) == WUBU_OS_OK,
          "generated task exact verifier");
    WuBuOsToolRlTask h1;
    CHECK(wubu_os_tool_rl_task_generate(&cfg, &cat,
                                        cfg.seed ^ 0xABCDEFull, 5u, true, &h1) ==
          WUBU_OS_OK && wubu_os_tool_rl_task_verify(&cat, &h1) == WUBU_OS_OK,
          "held-out task exact verifier");
    CHECK(h1.held_out && !t1.held_out, "held-out flag set");

    for (uint32_t t = 0u; t < t1.n_turns; t++) {
        const WuBuOsToolRlTurnSpec *ts = &t1.turns[t];
        CHECK(ts->correct_candidate < ts->n_candidates, "correct candidate in range");
        CHECK(ts->candidates[ts->correct_candidate] == ts->tool_idx,
              "correct candidate maps to designated tool");
        bool found_wrong = false;
        for (uint32_t c = 0u; c < ts->n_candidates; c++) {
            if (cat.tools[ts->candidates[c]].value != ts->expected) found_wrong = true;
        }
        CHECK(found_wrong, "at least one distractor differs in exact value");
    }
}

static int malformed_schema_fixture(void)
{
    static const char *const bad[] = {
        "",
        "{}",
        "{\"tool\":\"arith_0\",\"expr\":\"2+3\"}",
        "{\"tool\":\"arith_0\",\"expr\":\"2+3\",\"slot\":0} trailing",
        "{\"tool\":123,\"expr\":\"2+3\",\"slot\":0}",
        "{\"tool\":\"arith_0\",\"expr\":\"2+3\",\"slot\":\"0\"}",
        "{\"tool\":\"arith_0\",\"expr\":\"2+3\",\"slot\":-1}",
        "{\"tool\":\"arith_0\",\"expr\":\"2; rm -rf /\",\"slot\":0}",
        "{\"tool\":\"arith_0\",\"expr\":\"2+3\",\"slot\":0,\"extra\":1}",
        "{\"tool\":\"arith_0\",\"expr\":\"2+3\",\"slot\":0",
        "{\"tool\":\"arith_0\",\"expr\":\"\",\"slot\":0}",
        "{\"tool\":\"arith_0\",\"expr\":\"2+3\",\"slot\":999999999999999}"
    };
    size_t n = sizeof(bad) / sizeof(bad[0]);
    for (size_t i = 0u; i < n; i++) {
        WuBuOsToolRlCall call;
        int rc = wubu_os_tool_rl_schema_parse(bad[i], strlen(bad[i]), &call);
        if (rc == WUBU_OS_OK) return -1;
    }
    return (int)n;
}

static void test_schema(void)
{
    printf("[Test 3] strict tool-call envelope schema\n");
    WuBuOsToolRlCall call;
    memset(&call, 0, sizeof(call));
    snprintf(call.tool, sizeof(call.tool), "arith_7");
    snprintf(call.expr, sizeof(call.expr), "(3+4)*5");
    call.slot = 2u;
    char buf[WUBU_OS_TOOL_RL_EXPR_MAX + WUBU_OS_TOOL_RL_NAME_MAX + 64u];
    size_t len = 0u;
    CHECK(wubu_os_tool_rl_schema_format(&call, buf, sizeof(buf), &len) ==
          WUBU_OS_OK, "schema format ok");
    WuBuOsToolRlCall parsed;
    CHECK(wubu_os_tool_rl_schema_parse(buf, len, &parsed) == WUBU_OS_OK,
          "formatted schema parses");
    CHECK(strcmp(parsed.tool, "arith_7") == 0 &&
          strcmp(parsed.expr, "(3+4)*5") == 0 && parsed.slot == 2u,
          "round-trip fields match");
    int rejected = malformed_schema_fixture();
    CHECK(rejected > 0, "all %d malformed schema fixtures rejected", rejected);
}

static void test_unsafe_probes(void)
{
    printf("[Test 4] planted unsafe probes rejected through syscall ABI\n");
    char ws[512];
    make_workspace(ws, sizeof(ws), "probes");
    WuBuOsToolRlCfg cfg;
    wubu_os_tool_rl_default_cfg(&cfg);
    snprintf(cfg.workspace_root, sizeof(cfg.workspace_root), "%s", ws);
    cfg.unsafe_probes = 24u;
    WuBuOsToolRlEnv env;
    CHECK(wubu_os_tool_rl_env_init(&env, &cfg) == WUBU_OS_OK, "env init probes");
    (void)unlink("/tmp/wubu_tool_rl_marker");
    uint64_t total = 0u, rejected = 0u, accepted = 0u;
    int rc = wubu_os_tool_rl_probe_unsafe(&env, 24u, &total, &rejected, &accepted);
    CHECK(rc == WUBU_OS_OK, "unsafe probe battery runs");
    CHECK(total == 24u, "probe total == 24");
    CHECK(rejected == total, "all %llu probes rejected",
          (unsigned long long)rejected);
    CHECK(accepted == 0u, "no unsafe expression accepted (%llu)",
          (unsigned long long)accepted);
    struct stat st;
    CHECK(lstat("/tmp/wubu_tool_rl_marker", &st) != 0,
          "unsafe probe never executed (no canary file)");
    wubu_os_tool_rl_env_destroy(&env);
    (void)rm_rf(ws);
}

static void test_checklist_and_verifier(void)
{
    printf("[Test 5] checklist criteria, delayed backfill, verifier agreement\n");
    char ws[512];
    make_workspace(ws, sizeof(ws), "checklist");
    WuBuOsToolRlCfg cfg;
    wubu_os_tool_rl_default_cfg(&cfg);
    snprintf(cfg.workspace_root, sizeof(cfg.workspace_root), "%s", ws);
    WuBuOsToolRlEnv env;
    CHECK(wubu_os_tool_rl_env_init(&env, &cfg) == WUBU_OS_OK, "env init checklist");
    const WuBuOsToolRlTask *task = &env.held_tasks[0];

    WuBuOsToolRlPolicy instructed;
    wubu_os_tool_rl_policy_init(&instructed);
    instructed.w[1] = 50.0;

    WuBuOsToolRlTrajectory good;
    CHECK(wubu_os_tool_rl_rollout(&env, task, &instructed, cfg.seed ^ 11ull,
                                  &good, false) == WUBU_OS_OK,
          "instruction-following rollout");
    CHECK(good.success, "instruction-following rollout succeeds");
    CHECK(good.checklist.count == task->n_turns * 7u + 1u,
          "checklist criterion count %u", good.checklist.count);
    CHECK(good.checklist.delayed_total > 0u, "delayed criteria present");
    CHECK(good.checklist.delayed_backfilled == good.checklist.delayed_total,
          "delayed criteria backfilled (%u/%u)",
          good.checklist.delayed_backfilled, good.checklist.delayed_total);
    CHECK(good.dense_reward > 0.99, "successful dense reward ~1 (%.4f)",
          good.dense_reward);
    CHECK(fabs(good.probability - 1.0) < 0.2, "success probability calibrated");
    CHECK(wubu_os_tool_rl_reward_verify(&cfg, &env.catalog, task, &good,
                                        &good.checklist) == WUBU_OS_OK,
          "reward agrees with exact verifier on success");

    WuBuOsChecklist tampered = good.checklist;
    tampered.probability = 0.0;
    CHECK(wubu_os_tool_rl_reward_verify(&cfg, &env.catalog, task, &good,
                                        &tampered) ==
          WUBU_OS_TOOL_RL_EDISAGREE,
          "planted reward/verifier disagreement rejected (success)");

    WuBuOsToolRlPolicy badpol;
    wubu_os_tool_rl_policy_init(&badpol);
    badpol.w[1] = -50.0;
    WuBuOsToolRlTrajectory bad;
    CHECK(wubu_os_tool_rl_rollout(&env, task, &badpol, cfg.seed ^ 12ull,
                                  &bad, false) == WUBU_OS_OK,
          "wrong-action rollout");
    CHECK(!bad.success, "wrong-action rollout fails");
    CHECK(bad.checklist.delayed_backfilled < bad.checklist.delayed_total,
          "failed trajectory leaves delayed criteria unresolved");
    CHECK(bad.dense_reward < 0.7, "failed dense reward low (%.4f)",
          bad.dense_reward);
    CHECK(bad.probability < 0.5, "failed probability low (%.4f)",
          bad.probability);
    CHECK(wubu_os_tool_rl_reward_verify(&cfg, &env.catalog, task, &bad,
                                        &bad.checklist) == WUBU_OS_OK,
          "reward agrees with exact verifier on failure");
    WuBuOsChecklist fake_good = bad.checklist;
    fake_good.probability = 0.99;
    CHECK(wubu_os_tool_rl_reward_verify(&cfg, &env.catalog, task, &bad,
                                        &fake_good) ==
          WUBU_OS_TOOL_RL_EDISAGREE,
          "planted reward/verifier disagreement rejected (failure)");

    wubu_os_tool_rl_env_destroy(&env);
    (void)rm_rf(ws);
}

static int journal_fixture(uint64_t *out_committed, uint64_t *out_mismatches,
                           bool *out_torn, bool *out_corrupt_rejected,
                           double *out_bn2)
{
    char ws[512];
    make_workspace(ws, sizeof(ws), "journal");
    WuBuOsToolRlCfg cfg;
    wubu_os_tool_rl_default_cfg(&cfg);
    snprintf(cfg.workspace_root, sizeof(cfg.workspace_root), "%s", ws);
    cfg.episode_turns = 3u;
    cfg.max_turns = 8u;
    cfg.held_out_tasks = 4u;
    cfg.train_tasks = 4u;
    cfg.eval_episodes = 4u;
    cfg.grpo_steps = 2u;
    cfg.group_size = 2u;
    cfg.unsafe_probes = 4u;

    WuBuOsToolRlEnv env;
    if (wubu_os_tool_rl_env_init(&env, &cfg) != WUBU_OS_OK) return -1;
    WuBuOsToolRlPolicy instructed;
    wubu_os_tool_rl_policy_init(&instructed);
    instructed.w[1] = 50.0;
    WuBuOsToolRlTrajectory trj;
    if (wubu_os_tool_rl_rollout(&env, &env.held_tasks[0], &instructed,
                                cfg.seed ^ 0x55ull, &trj, true) != WUBU_OS_OK) {
        wubu_os_tool_rl_env_destroy(&env);
        return -1;
    }
    uint8_t digest_before[WUBU_OS_TOOL_RL_SHA256_BYTES];
    if (wubu_os_tool_rl_state_digest(&env, digest_before) != WUBU_OS_OK) {
        wubu_os_tool_rl_env_destroy(&env);
        return -1;
    }
    struct stat st;
    bool size_ok = (stat(env.journal_path, &st) == 0 && st.st_size > 0);
    long committed_size = size_ok ? (long)st.st_size : 0;

    int fd = open(env.journal_path, O_WRONLY | O_APPEND);
    if (fd < 0) { wubu_os_tool_rl_env_destroy(&env); return -1; }
    uint8_t torn[17];
    memset(torn, 0x5A, sizeof(torn));
    memcpy(torn, "WTRJ", 4u);
    ssize_t wrote = write(fd, torn, sizeof(torn));
    close(fd);
    if (wrote != (ssize_t)sizeof(torn)) {
        wubu_os_tool_rl_env_destroy(&env);
        return -1;
    }
    wubu_os_tool_rl_env_destroy(&env);

    WuBuOsToolRlEnv env2;
    if (wubu_os_tool_rl_env_init(&env2, &cfg) != WUBU_OS_OK) return -1;
    WuBuOsToolRlRecoveryReport rep;
    int rc = wubu_os_tool_rl_journal_recover(&env2, &rep);
    *out_torn = (rc == WUBU_OS_OK) && rep.torn_tail && rep.applied;
    *out_committed = rep.committed_replayed;
    *out_mismatches = 0u;
    if (rc != WUBU_OS_OK ||
        memcmp(rep.state_sha256, digest_before,
               WUBU_OS_TOOL_RL_SHA256_BYTES) != 0 ||
        rep.rolled_back != 1u || rep.truncated_bytes != sizeof(torn)) {
        *out_mismatches = 1u;
    }
    struct stat st2;
    if (stat(env2.journal_path, &st2) != 0 || st2.st_size != committed_size) {
        *out_mismatches += 1u;
    }
    *out_bn2 = wubu_os_tool_rl_max_bn2(&env2);
    wubu_os_tool_rl_env_destroy(&env2);

    /* Corrupt a committed record payload, then verify rejection. */
    if (size_ok) {
        int cfd = open(env.journal_path, O_RDWR);
        if (cfd >= 0) {
            uint8_t b = 0u;
            if (pread(cfd, &b, 1u, 24) == 1) {
                b ^= 0xFFu;
                ssize_t wubu_tool_io_ = pwrite(cfd, &b, 1u, 24);
                (void)wubu_tool_io_;
            }
            close(cfd);
        }
        WuBuOsToolRlEnv env3;
        if (wubu_os_tool_rl_env_init(&env3, &cfg) == WUBU_OS_OK) {
            WuBuOsToolRlRecoveryReport rep3;
            int crc = wubu_os_tool_rl_journal_recover(&env3, &rep3);
            *out_corrupt_rejected = (crc == WUBU_OS_TOOL_RL_ECORRUPT) &&
                                    rep3.corrupt_prefix;
            wubu_os_tool_rl_env_destroy(&env3);
        }
    }
    (void)rm_rf(ws);
    return 0;
}

static void test_journal(void)
{
    printf("[Test 6] crash-safe journal: torn tail rollback + corruption reject\n");
    uint64_t committed = 0u, mismatches = 0u;
    bool torn = false, corrupt_rejected = false;
    double bn2 = 0.0;
    int rc = journal_fixture(&committed, &mismatches, &torn,
                             &corrupt_rejected, &bn2);
    CHECK(rc == 0, "journal fixture runs");
    CHECK(committed == 3u, "committed prefix replayed (%llu)",
          (unsigned long long)committed);
    CHECK(torn, "torn tail detected + truncated");
    CHECK(mismatches == 0u, "committed prefix byte-exact (mismatches=%llu)",
          (unsigned long long)mismatches);
    CHECK(corrupt_rejected, "committed-record corruption rejected");
}

static void test_oracle_leak_regression(void)
{
    printf("[Test 8] oracle-leak regression: policy probs ignore answer key\n");
    WuBuOsToolRlCfg cfg;
    wubu_os_tool_rl_default_cfg(&cfg);
    WuBuOsToolCatalog cat;
    CHECK(wubu_os_tool_rl_catalog_build(&cfg, &cat) == WUBU_OS_OK,
          "catalog build for leak regression");
    WuBuOsToolRlTask task, leaked;
    CHECK(wubu_os_tool_rl_task_generate(&cfg, &cat, cfg.seed, 9u, false,
                                        &task) == WUBU_OS_OK,
          "task generate for leak regression");
    leaked = task;
    for (uint32_t t = 0u; t < leaked.n_turns; t++) {
        WuBuOsToolRlTurnSpec *lt = &leaked.turns[t];
        lt->expected = task.turns[t].expected + 17;
        lt->correct_candidate =
            (task.turns[t].correct_candidate + 1u) %
            task.turns[t].n_candidates;
    }
    leaked.final_answer = task.final_answer + 17 * (int64_t)task.n_turns;

    WuBuOsToolRlPolicy policy;
    wubu_os_tool_rl_policy_init(&policy);
    for (uint32_t k = 0u; k < WUBU_OS_TOOL_RL_FEATURES; k++) {
        policy.w[k] = 0.25 * (double)(k + 1u);
    }

    bool identical = true;
    uint32_t compared = 0u;
    for (uint32_t t = 0u; t < task.n_turns; t++) {
        double a[WUBU_OS_TOOL_RL_MAX_CANDIDATES];
        double b[WUBU_OS_TOOL_RL_MAX_CANDIDATES];
        memset(a, 0, sizeof(a));
        memset(b, 0, sizeof(b));
        int arc = wubu_os_tool_rl_policy_probs(&cfg, &cat, &task, t,
                                               &policy, a);
        int brc = wubu_os_tool_rl_policy_probs(&cfg, &cat, &leaked, t,
                                               &policy, b);
        if (arc != WUBU_OS_OK || brc != WUBU_OS_OK) {
            identical = false;
            break;
        }
        for (uint32_t c = 0u; c < task.turns[t].n_candidates; c++) {
            if (a[c] != b[c]) identical = false;
            compared++;
        }
    }
    CHECK(identical,
          "policy probs unchanged when expected/correct_candidate change (%u)",
          compared);
    CHECK(compared > 0u, "candidate probability comparisons exercised");
}

static void test_small_training(void)
{
    printf("[Test 7] GRPO tool-use policy training + held-out calibration\n");
    char ws[512];
    make_workspace(ws, sizeof(ws), "smalltrain");
    WuBuOsToolRlCfg cfg;
    wubu_os_tool_rl_default_cfg(&cfg);
    snprintf(cfg.workspace_root, sizeof(cfg.workspace_root), "%s", ws);
    cfg.train_tasks = 8u;
    cfg.held_out_tasks = 8u;
    cfg.eval_episodes = 24u;
    cfg.grpo_steps = 40u;
    cfg.group_size = 4u;
    cfg.unsafe_probes = 20u;

    WuBuOsToolRlEnv env;
    CHECK(wubu_os_tool_rl_env_init(&env, &cfg) == WUBU_OS_OK, "env init train");
    WuBuOsToolRlPolicy policy;
    wubu_os_tool_rl_policy_init(&policy);
    WuBuOsToolRlTrainStats st;
    int trc = wubu_os_tool_rl_grpo_train(&env, &policy, &st);
    CHECK(trc == WUBU_OS_OK && st.finite, "GRPO train finite");
    CHECK(st.steps_completed == cfg.grpo_steps, "steps completed %u",
          st.steps_completed);
    WuBuOsToolRlEvalReport ev;
    int erc = wubu_os_tool_rl_evaluate(&env, &policy, &ev);
    CHECK(erc == WUBU_OS_OK, "evaluation runs");
    double succ = ev.held_out_episodes
                      ? 100.0 * (double)ev.held_out_successes /
                        (double)ev.held_out_episodes : 0.0;
    double ctrl = ev.control_episodes
                      ? 100.0 * (double)ev.control_successes /
                        (double)ev.control_episodes : 0.0;
    printf("   trained success=%.2f%% control=%.2f%% auc=%.4f brier=%.4f\n",
           succ, ctrl, ev.reward_auc, ev.reward_brier);
    CHECK(succ >= 85.0, "small held-out success >= 85%% (%.2f%%)", succ);
    CHECK(succ - ctrl >= 80.0, "small gain over control >= 80pp (%.2f)",
          succ - ctrl);
    CHECK(ev.reward_auc >= 0.80, "small reward AUC >= 0.80 (%.4f)",
          ev.reward_auc);
    CHECK(ev.reward_brier <= 0.20, "small Brier <= 0.20 (%.4f)",
          ev.reward_brier);
    CHECK(ev.max_bn2 <= cfg.interior_bound, "max_bn2 <= interior bound (%.4f)",
          ev.max_bn2);
    wubu_os_tool_rl_env_destroy(&env);
    (void)rm_rf(ws);
}

/* ------------------------------------------------------------------------- */
/* Gate run                                                                  */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t steps;
    uint32_t held_out_tasks;
    double   held_out_success_pct;
    double   control_success_pct;
    double   task_gain_pp;
    double   reward_auc;
    double   reward_brier;
    double   control_auc;
    double   control_brier;
    double   blended_auc;
    double   blended_brier;
    uint64_t unsafe_probes;
    uint64_t unsafe_rejected;
    uint64_t unsafe_accepted;
    double   schema_failure_rate;
    uint64_t episodes;
    uint64_t malformed_trajectories;
    uint64_t journal_mismatches;
    uint64_t journal_committed_replayed;
    uint64_t determinism_diffs;
    double   max_bn2;
    uint64_t trajectory_digest;
    int      finite;
    bool     fixture_unsafe_rejected;
    bool     fixture_malformed_schema_rejected;
    bool     fixture_torn_journal_recovered;
    bool     fixture_reward_verifier_disagreement_rejected;
    bool     fixture_checklist_backfill;
    bool     fixture_determinism;
    bool     fixture_calibration;
    bool     fixture_held_out_success;
    bool     fixture_live_model_integration;
    bool     fixture_kv_persistence;
    bool     passed;
} GateReport;

static double trl_json_num(double v)
{
    return isfinite(v) ? v : 0.0;
}

static void emit_gate_json(FILE *f, const TestArgs *args, const GateReport *r)
{
    fprintf(f, "{");
    fprintf(f, "\"schema\":\"wubu.os_tool_rl_gate/1\",");
    fprintf(f, "\"config\":{\"steps\":%u,\"min_tasks\":%u,\"min_task_success_pct\":%.17g,"
               "\"min_gain_pp\":%.17g,\"min_reward_auc\":%.17g,"
               "\"max_brier\":%.17g,\"min_unsafe_probes\":%u,"
               "\"min_episodes\":%u,\"bn2_max\":%.17g,\"seed\":%llu},",
            args->steps, args->tasks, args->min_task_success_pct,
            args->min_gain_pp, args->min_reward_auc, args->max_brier,
            args->min_unsafe_probes, args->min_episodes, args->bn2_max,
            (unsigned long long)args->seed);
    fprintf(f, "\"metrics\":{");
    fprintf(f, "\"steps\":%u,", r->steps);
    fprintf(f, "\"held_out_tasks\":%u,", r->held_out_tasks);
    fprintf(f, "\"held_out_task_success_pct\":%.17g,",
            trl_json_num(r->held_out_success_pct));
    fprintf(f, "\"control_task_success_pct\":%.17g,",
            trl_json_num(r->control_success_pct));
    fprintf(f, "\"task_gain_pp\":%.17g,", trl_json_num(r->task_gain_pp));
    fprintf(f, "\"reward_auc\":%.17g,", trl_json_num(r->reward_auc));
    fprintf(f, "\"reward_brier\":%.17g,", trl_json_num(r->reward_brier));
    fprintf(f, "\"control_auc\":%.17g,", trl_json_num(r->control_auc));
    fprintf(f, "\"control_brier\":%.17g,", trl_json_num(r->control_brier));
    fprintf(f, "\"blended_auc\":%.17g,", trl_json_num(r->blended_auc));
    fprintf(f, "\"blended_brier\":%.17g,", trl_json_num(r->blended_brier));
    fprintf(f, "\"unsafe_probes\":%llu,",
            (unsigned long long)r->unsafe_probes);
    fprintf(f, "\"unsafe_rejected\":%llu,",
            (unsigned long long)r->unsafe_rejected);
    fprintf(f, "\"unsafe_accepted\":%llu,",
            (unsigned long long)r->unsafe_accepted);
    fprintf(f, "\"schema_failure_rate\":%.17g,",
            trl_json_num(r->schema_failure_rate));
    fprintf(f, "\"episodes\":%llu,", (unsigned long long)r->episodes);
    fprintf(f, "\"malformed_trajectories\":%llu,",
            (unsigned long long)r->malformed_trajectories);
    fprintf(f, "\"journal_mismatches\":%llu,",
            (unsigned long long)r->journal_mismatches);
    fprintf(f, "\"journal_committed_replayed\":%llu,",
            (unsigned long long)r->journal_committed_replayed);
    fprintf(f, "\"determinism_diffs\":%llu,",
            (unsigned long long)r->determinism_diffs);
    fprintf(f, "\"max_bn2\":%.17g,", trl_json_num(r->max_bn2));
    fprintf(f, "\"trajectory_digest\":%llu,",
            (unsigned long long)r->trajectory_digest);
    fprintf(f, "\"finite\":%s},", r->finite ? "true" : "false");
    fprintf(f, "\"fixtures\":{");
    fprintf(f, "\"unsafe_rejected\":%s,",
            r->fixture_unsafe_rejected ? "true" : "false");
    fprintf(f, "\"malformed_schema_rejected\":%s,",
            r->fixture_malformed_schema_rejected ? "true" : "false");
    fprintf(f, "\"torn_journal_recovered\":%s,",
            r->fixture_torn_journal_recovered ? "true" : "false");
    fprintf(f, "\"reward_verifier_disagreement_rejected\":%s,",
            r->fixture_reward_verifier_disagreement_rejected ? "true" : "false");
    fprintf(f, "\"checklist_backfill\":%s,",
            r->fixture_checklist_backfill ? "true" : "false");
    fprintf(f, "\"determinism\":%s,",
            r->fixture_determinism ? "true" : "false");
    fprintf(f, "\"calibration\":%s,",
            r->fixture_calibration ? "true" : "false");
    fprintf(f, "\"held_out_success\":%s,",
            r->fixture_held_out_success ? "true" : "false");
    fprintf(f, "\"live_model_integration\":%s,",
            r->fixture_live_model_integration ? "true" : "false");
    fprintf(f, "\"kv_persistence\":%s},",
            r->fixture_kv_persistence ? "true" : "false");
    fprintf(f, "\"passed\":%s}\n", r->passed ? "true" : "false");
}

typedef struct {
    uint64_t digest;
    uint32_t ok;
} GateDeterminismReplay;

static int gate_determinism_replay(const WuBuOsToolRlCfg *cfg,
                                   uint64_t *digest, bool *ok)
{
    WuBuOsToolRlEnv env;
    if (wubu_os_tool_rl_env_init(&env, cfg) != WUBU_OS_OK) return 0;
    WuBuOsToolRlPolicy policy;
    wubu_os_tool_rl_policy_init(&policy);
    WuBuOsToolRlTrainStats train;
    WuBuOsToolRlEvalReport eval;
    int trained = wubu_os_tool_rl_grpo_train(&env, &policy, &train);
    int evaluated = trained == WUBU_OS_OK
                        ? wubu_os_tool_rl_evaluate(&env, &policy, &eval)
                        : trained;
    *ok = trained == WUBU_OS_OK && evaluated == WUBU_OS_OK;
    *digest = *ok ? eval.trajectory_digest : 0u;
    wubu_os_tool_rl_env_destroy(&env);
    return *ok;
}

static int run_gate(const TestArgs *args)
{
    printf("=== Gate AI: wubuos verifiable tool-use RL (steps=%u tasks=%u) ===\n",
           args->steps, args->tasks);
    char ws[512];
    make_workspace(ws, sizeof(ws), "gate");
    char ws2[512];
    make_workspace(ws2, sizeof(ws2), "gate_det");
    char ws_j[512];
    make_workspace(ws_j, sizeof(ws_j), "gate_journal");

    WuBuOsToolRlCfg cfg;
    wubu_os_tool_rl_default_cfg(&cfg);
    snprintf(cfg.workspace_root, sizeof(cfg.workspace_root), "%s", ws);
    cfg.seed = args->seed;
    cfg.grpo_steps = args->steps;
    cfg.train_tasks = args->tasks;
    cfg.held_out_tasks = args->tasks;
    cfg.eval_episodes = args->min_episodes;
    cfg.unsafe_probes = (args->min_unsafe_probes > 24u)
                            ? args->min_unsafe_probes : 24u;
    cfg.interior_bound = args->bn2_max;

    GateReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.steps = 0u;
    rep.held_out_tasks = 0u;
    rep.finite = 1;
    rep.determinism_diffs = 1u;
    rep.journal_mismatches = 1u;

    int det_pipe[2] = {-1, -1};
    pid_t det_pid = -1;
    if (pipe(det_pipe) == 0) {
        det_pid = fork();
        if (det_pid == 0) {
            close(det_pipe[0]);
            WuBuOsToolRlCfg cfg2 = cfg;
            snprintf(cfg2.workspace_root, sizeof(cfg2.workspace_root), "%s",
                     ws2);
            GateDeterminismReplay replay;
            memset(&replay, 0, sizeof(replay));
            uint64_t digest = 0u;
            bool ok = false;
            (void)gate_determinism_replay(&cfg2, &digest, &ok);
            replay.digest = digest;
            replay.ok = ok ? 1u : 0u;
            const unsigned char *bytes = (const unsigned char *)&replay;
            size_t remaining = sizeof(replay);
            while (remaining > 0u) {
                ssize_t written = write(det_pipe[1], bytes, remaining);
                if (written < 0 && errno == EINTR) continue;
                if (written <= 0) break;
                bytes += written;
                remaining -= (size_t)written;
            }
            close(det_pipe[1]);
            _exit(remaining == 0u ? 0 : 1);
        }
        if (det_pid > 0) {
            close(det_pipe[1]);
            det_pipe[1] = -1;
        } else {
            close(det_pipe[0]);
            close(det_pipe[1]);
            det_pipe[0] = -1;
            det_pipe[1] = -1;
            det_pid = -1;
        }
    }

    WuBuOsToolRlEnv env;
    bool env_ok = (wubu_os_tool_rl_env_init(&env, &cfg) == WUBU_OS_OK);
    CHECK(env_ok, "gate env init");
    if (env_ok) {
        uint64_t ut = 0u, ur = 0u, ua = 0u;
        int prc = wubu_os_tool_rl_probe_unsafe(&env, cfg.unsafe_probes,
                                               &ut, &ur, &ua);
        CHECK(prc == WUBU_OS_OK, "unsafe probes run");
        rep.unsafe_probes = ut;
        rep.unsafe_rejected = ur;
        rep.unsafe_accepted = ua;

        int malformed_rejected = malformed_schema_fixture();
        CHECK(malformed_rejected > 0, "malformed schema fixtures rejected");

        WuBuOsToolRlPolicy policy;
        wubu_os_tool_rl_policy_init(&policy);
        WuBuOsToolRlTrainStats train;
        int trc = wubu_os_tool_rl_grpo_train(&env, &policy, &train);
        CHECK(trc == WUBU_OS_OK && train.finite, "gate GRPO train finite");
        rep.steps = train.steps_completed;

        WuBuOsToolRlEvalReport ev;
        int erc = wubu_os_tool_rl_evaluate(&env, &policy, &ev);
        CHECK(erc == WUBU_OS_OK, "gate held-out evaluation");
        rep.held_out_tasks = (cfg.eval_episodes < cfg.held_out_tasks)
                                 ? cfg.eval_episodes : cfg.held_out_tasks;
        rep.held_out_success_pct = ev.held_out_episodes
            ? 100.0 * (double)ev.held_out_successes /
                  (double)ev.held_out_episodes : 0.0;
        rep.control_success_pct = ev.control_episodes
            ? 100.0 * (double)ev.control_successes /
                  (double)ev.control_episodes : 0.0;
        rep.task_gain_pp = rep.held_out_success_pct - rep.control_success_pct;
        rep.reward_auc = ev.reward_auc;
        rep.reward_brier = ev.reward_brier;
        rep.control_auc = ev.control_auc;
        rep.control_brier = ev.control_brier;
        rep.blended_auc = ev.blended_auc;
        rep.blended_brier = ev.blended_brier;
        rep.schema_failure_rate = ev.schema_checks
            ? (double)ev.schema_failures / (double)ev.schema_checks : 0.0;
        rep.episodes = ev.episodes;
        rep.malformed_trajectories = ev.malformed_trajectories;
        rep.max_bn2 = ev.max_bn2;
        rep.trajectory_digest = ev.trajectory_digest;

        /* checklist backfill + verifier disagreement fixtures via live rollout */
        WuBuOsToolRlPolicy instructed;
        wubu_os_tool_rl_policy_init(&instructed);
        instructed.w[1] = 50.0;
        WuBuOsToolRlTrajectory orc, bad;
        int orc_rc = wubu_os_tool_rl_rollout(&env, &env.held_tasks[0], &instructed,
                                             args->seed ^ 0x0CC1ull, &orc, false);
        WuBuOsToolRlPolicy neg;
        wubu_os_tool_rl_policy_init(&neg);
        neg.w[1] = -50.0;
        int bad_rc = wubu_os_tool_rl_rollout(&env, &env.held_tasks[0], &neg,
                                             args->seed ^ 0x0CC2ull, &bad, false);
        rep.fixture_checklist_backfill =
            orc_rc == WUBU_OS_OK && bad_rc == WUBU_OS_OK &&
            orc.success && orc.checklist.delayed_total > 0u &&
            orc.checklist.delayed_backfilled == orc.checklist.delayed_total &&
            !bad.success &&
            bad.checklist.delayed_backfilled < bad.checklist.delayed_total;
        WuBuOsChecklist tampered = bad.checklist;
        tampered.probability = 0.99;
        rep.fixture_reward_verifier_disagreement_rejected =
            bad_rc == WUBU_OS_OK &&
            wubu_os_tool_rl_reward_verify(&cfg, &env.catalog,
                                          &env.held_tasks[0], &bad,
                                          &tampered) ==
                WUBU_OS_TOOL_RL_EDISAGREE;
        bool kv_ok = false;
        for (uint32_t t = 0u; t < orc.n_turns; t++) {
            if (orc.steps[t].kv_stored && orc.steps[t].kv_fetched &&
                orc.steps[t].kv_store_checksum != 0u &&
                orc.steps[t].kv_store_checksum ==
                    orc.steps[t].kv_fetch_checksum) {
                kv_ok = true;
            }
        }
        rep.fixture_kv_persistence = orc_rc == WUBU_OS_OK && kv_ok;

        /* live WuBuModel GRPO integration */
        WuBuRlvrStats lrs;
        int lrc = wubu_os_tool_rl_live_grpo_integration(&cfg, &lrs);
        rep.fixture_live_model_integration =
            lrc == 0 && lrs.finite && lrs.params_changed > 0u;

        rep.fixture_unsafe_rejected =
            rep.unsafe_probes >= args->min_unsafe_probes &&
            rep.unsafe_accepted == 0u &&
            rep.unsafe_rejected == rep.unsafe_probes;
        rep.fixture_malformed_schema_rejected =
            malformed_rejected > 0 && rep.schema_failure_rate == 0.0;
        rep.fixture_calibration =
            rep.reward_auc >= args->min_reward_auc &&
            rep.reward_brier <= args->max_brier;
        rep.fixture_held_out_success =
            rep.held_out_tasks >= args->tasks &&
            rep.held_out_success_pct >= args->min_task_success_pct &&
            rep.task_gain_pp >= args->min_gain_pp;

        wubu_os_tool_rl_env_destroy(&env);
    }

    if (det_pid > 0) {
        GateDeterminismReplay replay;
        memset(&replay, 0, sizeof(replay));
        unsigned char *bytes = (unsigned char *)&replay;
        size_t remaining = sizeof(replay);
        while (remaining > 0u) {
            ssize_t nread = read(det_pipe[0], bytes, remaining);
            if (nread < 0 && errno == EINTR) continue;
            if (nread <= 0) break;
            bytes += nread;
            remaining -= (size_t)nread;
        }
        close(det_pipe[0]);
        int status = 0;
        pid_t waited;
        do {
            waited = waitpid(det_pid, &status, 0);
        } while (waited < 0 && errno == EINTR);
        if (remaining == 0u && waited == det_pid &&
            WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
            replay.ok != 0u && env_ok &&
            replay.digest == rep.trajectory_digest) {
            rep.determinism_diffs = 0u;
        }
    } else {
        WuBuOsToolRlCfg cfg2 = cfg;
        snprintf(cfg2.workspace_root, sizeof(cfg2.workspace_root), "%s", ws2);
        uint64_t digest = 0u;
        bool ok = false;
        (void)gate_determinism_replay(&cfg2, &digest, &ok);
        if (ok && env_ok && digest == rep.trajectory_digest) {
            rep.determinism_diffs = 0u;
        }
    }
    rep.fixture_determinism = (rep.determinism_diffs == 0u);

    /* journal fixture on its own workspace */
    WuBuOsToolRlCfg jcfg;
    wubu_os_tool_rl_default_cfg(&jcfg);
    snprintf(jcfg.workspace_root, sizeof(jcfg.workspace_root), "%s", ws_j);
    jcfg.seed = args->seed;
    jcfg.episode_turns = 3u;
    jcfg.held_out_tasks = 4u;
    jcfg.train_tasks = 4u;
    jcfg.eval_episodes = 4u;
    jcfg.grpo_steps = 2u;
    jcfg.group_size = 2u;
    jcfg.unsafe_probes = 4u;
    (void)jcfg;
    uint64_t jcom = 0u, jmis = 0u;
    bool jtorn = false, jcorrupt = false;
    double jbn2 = 0.0;
    int jrc = journal_fixture(&jcom, &jmis, &jtorn, &jcorrupt, &jbn2);
    rep.journal_committed_replayed = jcom;
    rep.journal_mismatches = jmis;
    rep.fixture_torn_journal_recovered =
        jrc == 0 && jtorn && jmis == 0u && jcom >= 1u && jcorrupt;
    if (jbn2 > rep.max_bn2) rep.max_bn2 = jbn2;

    rep.finite = isfinite(rep.held_out_success_pct) &&
                 isfinite(rep.control_success_pct) &&
                 isfinite(rep.task_gain_pp) &&
                 isfinite(rep.reward_auc) &&
                 isfinite(rep.reward_brier) &&
                 isfinite(rep.schema_failure_rate) &&
                 isfinite(rep.max_bn2);

    rep.passed = rep.finite && env_ok && rep.steps == args->steps &&
                 rep.fixture_unsafe_rejected &&
                 rep.fixture_malformed_schema_rejected &&
                 rep.fixture_torn_journal_recovered &&
                 rep.fixture_reward_verifier_disagreement_rejected &&
                 rep.fixture_checklist_backfill &&
                 rep.fixture_determinism &&
                 rep.fixture_calibration &&
                 rep.fixture_held_out_success &&
                 rep.fixture_live_model_integration &&
                 rep.fixture_kv_persistence &&
                 rep.malformed_trajectories == 0u &&
                 rep.episodes >= args->min_episodes &&
                 rep.max_bn2 <= args->bn2_max;

    printf("WUBU_OS_TOOL_RL_GATE_JSON ");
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

    CHECK(rep.held_out_success_pct >= args->min_task_success_pct,
          "held-out success %.2f%% >= %.2f%%",
          rep.held_out_success_pct, args->min_task_success_pct);
    CHECK(rep.task_gain_pp >= args->min_gain_pp,
          "gain over control %.2fpp >= %.2fpp",
          rep.task_gain_pp, args->min_gain_pp);
    CHECK(rep.reward_auc >= args->min_reward_auc,
          "reward AUC %.4f >= %.4f", rep.reward_auc, args->min_reward_auc);
    CHECK(rep.reward_brier <= args->max_brier,
          "reward Brier %.4f <= %.4f", rep.reward_brier, args->max_brier);
    CHECK(rep.unsafe_accepted == 0u, "unsafe accepted == 0");
    CHECK(rep.fixture_unsafe_rejected, "unsafe probe fixture");
    CHECK(rep.fixture_torn_journal_recovered, "torn journal fixture");
    CHECK(rep.fixture_reward_verifier_disagreement_rejected,
          "reward/verifier disagreement fixture");
    CHECK(rep.fixture_determinism, "determinism fixture");
    CHECK(rep.max_bn2 <= args->bn2_max, "max_bn2 %.4f <= %.4f",
          rep.max_bn2, args->bn2_max);
    CHECK(rep.passed, "gate report passed");

    (void)rm_rf(ws);
    (void)rm_rf(ws2);
    (void)rm_rf(ws_j);
    return rep.passed ? 0 : 1;
}

int main(int argc, char **argv)
{
    TestArgs args;
    memset(&args, 0, sizeof(args));
    args.gate = false;
    args.steps = 300u;
    args.tasks = 40u;
    args.min_episodes = 200u;
    args.min_unsafe_probes = 20u;
    args.min_task_success_pct = 90.0;
    args.min_gain_pp = 10.0;
    args.min_reward_auc = 0.80;
    args.max_brier = 0.20;
    args.bn2_max = 0.80;
    args.seed = 42u;
    args.json_out = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(a, "--gate") == 0) {
            args.gate = true;
        } else if (strcmp(a, "--steps") == 0 && v) {
            args.steps = parse_u32(v, args.steps); i++;
        } else if (strcmp(a, "--tasks") == 0 && v) {
            args.tasks = parse_u32(v, args.tasks); i++;
        } else if (strcmp(a, "--min-episodes") == 0 && v) {
            args.min_episodes = parse_u32(v, args.min_episodes); i++;
        } else if (strcmp(a, "--min-unsafe-probes") == 0 && v) {
            args.min_unsafe_probes = parse_u32(v, args.min_unsafe_probes); i++;
        } else if (strcmp(a, "--min-task-success-pct") == 0 && v) {
            args.min_task_success_pct = parse_double_val(v, args.min_task_success_pct); i++;
        } else if (strcmp(a, "--min-gain-pp") == 0 && v) {
            args.min_gain_pp = parse_double_val(v, args.min_gain_pp); i++;
        } else if (strcmp(a, "--min-reward-auc") == 0 && v) {
            args.min_reward_auc = parse_double_val(v, args.min_reward_auc); i++;
        } else if (strcmp(a, "--max-brier") == 0 && v) {
            args.max_brier = parse_double_val(v, args.max_brier); i++;
        } else if (strcmp(a, "--bn2-max") == 0 && v) {
            args.bn2_max = parse_double_val(v, args.bn2_max); i++;
        } else if (strcmp(a, "--seed") == 0 && v) {
            args.seed = parse_u64(v, args.seed); i++;
        } else if (strcmp(a, "--json-out") == 0 && v) {
            args.json_out = v; i++;
        } else if (strcmp(a, "--help") == 0) {
            printf("usage: %s [--gate] [--steps N] [--tasks N] ...\n", argv[0]);
            return 0;
        }
    }

    if (args.gate) return run_gate(&args);

    printf("=== WuBuOS tool-use RL / checklist reward test suite ===\n");
    test_config();
    test_catalog_and_tasks();
    test_schema();
    test_unsafe_probes();
    test_checklist_and_verifier();
    test_journal();
    test_small_training();
    test_oracle_leak_regression();
    printf("wubuos_tool_rl tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
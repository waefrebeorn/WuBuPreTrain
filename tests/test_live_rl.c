/*
 * test_live_rl.c -- Unit + live integration tests for the verifiable RL
 *                   post-training loop over held-out math, code and OS-shell
 *                   tasks (exact verifiers, stability guards, rollback).
 */
#include "wubu_live_rl.h"
#include "wubu_model.h"
#include "wubu_os.h"
#include "wubu_rlvr.h"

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

typedef struct {
    int suite_ok;
    int verifier_exact_ok;
    int verifier_reject_ok;
    int os_kernel_ok;
    int eval_ok;
    int live_train_ok;
    int rollback_guard_ok;
    int instability_rollback_ok;
    int report_ok;
} LiveFixtures;

static int parse_u32_flag(const char *s, uint32_t *out)
{
    if (!s || !out) return -1;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (!end || *end != '\0') return -1;
    *out = (uint32_t)v;
    return 0;
}

static int parse_u64_flag(const char *s, uint64_t *out)
{
    if (!s || !out) return -1;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static bool task_for_domain(const WuBuLiveRlSuite *s, uint32_t domain,
                            const WuBuLiveRlTask **out)
{
    for (size_t i = 0u; i < s->n_train; i++) {
        if (s->train[i].domain == domain) { *out = &s->train[i]; return true; }
    }
    return false;
}

static void test_suite_and_verifiers(LiveFixtures *fx)
{
    printf("[Test 1] disjoint held-out suite + exact verifiers\n");
    WuBuLiveRlSuiteCfg scfg;
    wubu_live_rl_default_suite_cfg(&scfg);
    scfg.train_per_domain = 6u;
    scfg.heldout_per_domain = 4u;
    scfg.operand_max = 9u;
    scfg.max_digits = 2u;

    WuBuLiveRlSuite suite;
    int rc = wubu_live_rl_suite_build(&scfg, &suite);
    CHECK(rc == WUBU_LIVE_RL_OK, "suite builds (rc=%d)", rc);
    if (rc != WUBU_LIVE_RL_OK) return;
    CHECK(suite.overlap == 0u, "train and held-out suites are disjoint");
    CHECK(suite.n_train == 18u && suite.n_held == 12u,
          "counts per domain honoured (%zu/%zu)", suite.n_train, suite.n_held);
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_DOMAINS; d++) {
        CHECK(suite.domain_train[d] == 6u && suite.domain_held[d] == 4u,
              "domain %u train/held counts", d);
    }
    fx->suite_ok = (suite.overlap == 0u && suite.n_train == 18u &&
                    suite.n_held == 12u);

    int all_exact_ok = 1;
    for (uint32_t domain = 0u; domain < WUBU_LIVE_RL_DOMAINS; domain++) {
        const WuBuLiveRlTask *task = NULL;
        CHECK(task_for_domain(&suite, domain, &task), "domain %u task present", domain);
        if (!task) { all_exact_ok = 0; continue; }

        double reward = -1.0, exact = -1.0, shape = -1.0;
        int64_t answer = -1;
        int vrc = wubu_live_rl_verify(task, task->digits, &reward, &exact,
                                      &shape, &answer);
        CHECK(vrc == WUBU_LIVE_RL_OK && exact == 1.0 && reward == 1.0,
              "domain %u exact verifier accepts exact answer", domain);
        CHECK(answer == task->expected, "domain %u answer matches expected", domain);
        CHECK(shape == 1.0, "domain %u digit shape == 1 for exact", domain);
        if (!(vrc == WUBU_LIVE_RL_OK && exact == 1.0 && shape == 1.0 &&
              answer == task->expected)) all_exact_ok = 0;

        char wrong[WUBU_LIVE_RL_DIGITS_MAX + 1u];
        snprintf(wrong, sizeof(wrong), "%lld",
                 (long long)(task->expected == 0 ? 1 : 0));
        vrc = wubu_live_rl_verify(task, wrong, &reward, &exact, &shape, &answer);
        CHECK(vrc == WUBU_LIVE_RL_OK && exact == 0.0,
              "domain %u rejects wrong answer", domain);
        if (!(vrc == WUBU_LIVE_RL_OK && exact == 0.0)) all_exact_ok = 0;

        vrc = wubu_live_rl_verify(task, "not-a-number", &reward, &exact,
                                  &shape, &answer);
        CHECK(vrc == WUBU_LIVE_RL_OK && exact == 0.0,
              "domain %u rejects malformed completion", domain);
        if (!(vrc == WUBU_LIVE_RL_OK && exact == 0.0)) all_exact_ok = 0;
    }
    fx->verifier_exact_ok = all_exact_ok;

    /* The OS domain must use the WuBuOS trapped evaluator: an unsafe expression
     * is rejected by the verifier, not scored as correct. */
    const WuBuLiveRlTask *os_task = NULL;
    if (task_for_domain(&suite, WUBU_LIVE_RL_DOMAIN_OS, &os_task)) {
        WuBuLiveRlTask bad = *os_task;
        snprintf(bad.expr, sizeof(bad.expr), "1; rm -rf /");
        double reward = 1.0, exact = 1.0, shape = 1.0;
        int64_t answer = 0;
        int brc = wubu_live_rl_verify(&bad, "1", &reward, &exact, &shape, &answer);
        CHECK(brc == WUBU_LIVE_RL_ERR_VERIFIER, "unsafe OS expression rejected");
        fx->verifier_reject_ok = (brc == WUBU_LIVE_RL_ERR_VERIFIER);

        WuBuOSConfig ocfg;
        wubu_os_default_config(&ocfg);
        WuBuOS os;
        memset(&os, 0, sizeof(os));
        int irc = wubu_os_init(&os, &ocfg);
        CHECK(irc == 0, "WuBuOS kernel init for OS-shell domain");
        if (irc == 0) {
            WuBuOSSyscall call;
            memset(&call, 0, sizeof(call));
            call.op = WUBU_OS_SYSCALL_TOOL_EXEC;
            call.expr = os_task->expr;
            call.expr_len = strlen(os_task->expr);
            int src = wubu_os_submit(&os, &call);
            uint64_t dispatched = 0u;
            int rrc = (src == 0) ? wubu_os_run_pending(&os, &dispatched) : -1;
            CHECK(src == 0 && rrc == 0 && dispatched == 1u,
                  "OS shell task executes through wubu_os_submit/run_pending");
            fx->os_kernel_ok = (src == 0 && rrc == 0 && dispatched == 1u);
            wubu_os_destroy(&os);
        }
    }

    wubu_live_rl_suite_free(&suite);
}

static void test_eval_and_training(LiveFixtures *fx, uint32_t train_tasks,
                                   uint32_t heldout_tasks, uint32_t steps,
                                   uint64_t seed)
{
    printf("[Test 2] held-out evaluator + live GRPO training\n");
    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    mcfg.n_layers = 1u;
    mcfg.d_model = 32u;
    mcfg.n_heads = 4u;
    mcfg.d_ff = 64u;
    mcfg.ctx_len = 64u;

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &mcfg, seed) != 0 || m.params == NULL) {
        CHECK(0, "tiny WuBuModel init");
        return;
    }

    WuBuLiveRlCfg cfg;
    wubu_live_rl_default_cfg(&cfg);
    cfg.suite.train_per_domain = train_tasks;
    cfg.suite.heldout_per_domain = heldout_tasks;
    cfg.suite.operand_max = 6u;
    cfg.suite.max_digits = 1u;
    cfg.suite.train_seed = seed ^ 0xA1ull;
    cfg.suite.heldout_seed = seed ^ 0xB2ull;
    cfg.steps = steps;
    cfg.group_size = 2u;
    cfg.tasks_per_step = 1u;
    cfg.ppo_epochs = 1u;
    cfg.eval_every = 1u;
    cfg.lr = 0.02;
    cfg.beta = 0.02;
    cfg.max_bn2 = 1.0;
    cfg.max_kl = 1.0;
    cfg.max_drop_pp = 100.0;
    cfg.seed = seed;

    WuBuLiveRlStats st;
    int rc = wubu_live_rl_train(&m, &cfg, &st);
    CHECK(rc == WUBU_LIVE_RL_OK, "live RL train returns OK (rc=%d)", rc);
    CHECK(st.finite, "live RL stats finite");
    CHECK(st.steps_done == steps, "all steps completed (%u/%u)", st.steps_done, steps);
    CHECK(st.max_bn2 <= cfg.max_bn2, "ball norm within bound (%.5f <= %.5f)",
          st.max_bn2, cfg.max_bn2);
    CHECK(st.mean_kl <= cfg.max_kl, "KL within bound (%.5f <= %.5f)",
          st.mean_kl, cfg.max_kl);
    CHECK(st.params_changed > 0u, "live parameters changed (%llu)",
          (unsigned long long)st.params_changed);
    CHECK(st.rollouts == steps * cfg.group_size, "rollout count matches");

    WuBuLiveRlEval ev;
    WuBuLiveRlSuiteCfg scfg = cfg.suite;
    WuBuLiveRlSuite suite;
    int brc = wubu_live_rl_suite_build(&scfg, &suite);
    CHECK(brc == WUBU_LIVE_RL_OK && suite.overlap == 0u,
          "held-out suite rebuild disjoint");
    if (brc == WUBU_LIVE_RL_OK) {
        int erc = wubu_live_rl_evaluate(&m, suite.held, suite.n_held, &ev);
        CHECK(erc == WUBU_LIVE_RL_OK && ev.finite && ev.n_tasks == suite.n_held,
              "held-out evaluator runs over every held-out task");
        CHECK(ev.overall_accuracy >= 0.0 && ev.overall_accuracy <= 1.0,
              "held-out accuracy in [0,1]");
        fx->eval_ok = (erc == WUBU_LIVE_RL_OK && ev.finite);
        wubu_live_rl_suite_free(&suite);
    }

    fx->live_train_ok = (rc == WUBU_LIVE_RL_OK && st.finite &&
                         st.params_changed > 0u && st.max_bn2 <= cfg.max_bn2);
    wubu_free(&m);
}

static void test_rollback_guard(LiveFixtures *fx)
{
    printf("[Test 3] checkpoint rollback guard\n");
    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    mcfg.n_layers = 1u;
    mcfg.d_model = 16u;
    mcfg.n_heads = 2u;
    mcfg.d_ff = 32u;
    mcfg.ctx_len = 32u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &mcfg, 99u) != 0 || m.params == NULL) {
        CHECK(0, "rollback guard model init");
        return;
    }
    float *best = (float *)malloc(m.n_params * sizeof(float));
    if (!best) { CHECK(0, "rollback best alloc"); wubu_free(&m); return; }
    memcpy(best, m.params, m.n_params * sizeof(float));

    /* No-regression path: a small dip inside max_drop_pp leaves params alone. */
    m.params[0] = best[0] + 1.0f;
    float kept = m.params[0];
    int rc = wubu_live_rl_guard_regression(&m, best, m.n_params, 0.50, 0.48, 5.0);
    CHECK(rc == 0 && m.params[0] == kept, "no rollback within max_drop_pp");

    /* Regression path: restoring the best snapshot rolls the param back. */
    rc = wubu_live_rl_guard_regression(&m, best, m.n_params, 0.50, 0.30, 5.0);
    CHECK(rc == 1 && m.params[0] == best[0], "rollback restores best snapshot");

    /* Better accuracy is never treated as regression. */
    rc = wubu_live_rl_guard_regression(&m, best, m.n_params, 0.50, 0.60, 5.0);
    CHECK(rc == 0, "improved accuracy never rolls back");

    fx->rollback_guard_ok = 1;
    free(best);
    wubu_free(&m);
}

static void test_instability_rollback(LiveFixtures *fx)
{
    printf("[Test 4] instability guard restores the best snapshot\n");
    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    mcfg.n_layers = 1u;
    mcfg.d_model = 16u;
    mcfg.n_heads = 2u;
    mcfg.d_ff = 32u;
    mcfg.ctx_len = 32u;

    WuBuLiveRlCfg cfg;
    wubu_live_rl_default_cfg(&cfg);
    cfg.suite.train_per_domain = 1u;
    cfg.suite.heldout_per_domain = 1u;
    cfg.suite.operand_max = 9u;
    cfg.suite.max_digits = 2u;
    cfg.steps = 1u;
    cfg.group_size = 4u;
    cfg.tasks_per_step = 1u;
    cfg.ppo_epochs = 1u;
    cfg.eval_every = 1u;
    cfg.lr = 0.05;
    cfg.beta = 0.05;
    cfg.max_kl = 1.0;
    cfg.max_drop_pp = 100.0;

    /* The instability guard trips on the measured ball norm of the sampled
     * group, so the fixture must first observe a group carrying a non-zero
     * advantage.  With a near-uniform tiny model an all-tied (all-wrong)
     * group produces no gradient at all, which would silently make the
     * fixture pass or fail on sampler luck or on the current all-on
     * curvature scale.  Calibrate on the real model instead: run with a
     * permissive bound, keep the first seed whose group yields a non-zero
     * max_bn2 (and a real parameter change), then re-run a fresh identical
     * model with the bound set to half that measured value. */
    double measured_bn2 = 0.0;
    uint64_t probe_seed = 5u;
    for (uint32_t attempt = 0u; attempt < 64u && measured_bn2 <= 0.0; attempt++) {
        WuBuModel probe;
        memset(&probe, 0, sizeof(probe));
        if (wubu_init(&probe, &mcfg, 77u) != 0 || probe.params == NULL) {
            CHECK(0, "instability probe model init");
            break;
        }
        WuBuLiveRlCfg pcfg = cfg;
        pcfg.max_bn2 = 1e9; /* permissive: measure without tripping */
        pcfg.seed = probe_seed;
        WuBuLiveRlStats pst;
        int prc = wubu_live_rl_train(&probe, &pcfg, &pst);
        /* Negative control: a permissive bound must not roll back and must
         * actually move parameters, so the tight-bound trip below is the
         * guard and not a no-op update. */
        if (prc == WUBU_LIVE_RL_OK && pst.finite && isfinite(pst.max_bn2) &&
            pst.max_bn2 > 0.0 && pst.rollbacks == 0u &&
            pst.params_changed > 0u)
            measured_bn2 = pst.max_bn2;
        wubu_free(&probe);
        probe_seed++;
    }
    CHECK(measured_bn2 > 0.0,
          "instability fixture found a non-zero-advantage group");
    if (measured_bn2 <= 0.0) return;
    cfg.seed = probe_seed - 1u;

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &mcfg, 77u) != 0 || m.params == NULL) {
        CHECK(0, "instability guard model init");
        return;
    }
    float *orig = (float *)malloc(m.n_params * sizeof(float));
    if (!orig) { CHECK(0, "instability orig alloc"); wubu_free(&m); return; }
    memcpy(orig, m.params, m.n_params * sizeof(float));

    cfg.max_bn2 = 0.5 * measured_bn2; /* strictly below the measured ball norm */

    WuBuLiveRlStats st;
    int rc = wubu_live_rl_train(&m, &cfg, &st);
    CHECK(rc == WUBU_LIVE_RL_OK, "instability run completes via rollback (rc=%d)", rc);
    CHECK(st.max_bn2 > cfg.max_bn2, "instability overshoots the bound (%.6g > %.6g)",
          st.max_bn2, cfg.max_bn2);
    CHECK(st.rollbacks >= 1u, "instability triggers rollback (%u)", st.rollbacks);
    CHECK(st.params_changed == 0u, "model restored to snapshot after rollback");

    int same = 1;
    for (size_t i = 0u; i < m.n_params; i++) {
        if (m.params[i] != orig[i]) { same = 0; break; }
    }
    CHECK(same, "parameters bit-identical to pre-training snapshot");
    fx->instability_rollback_ok = (st.rollbacks >= 1u && st.params_changed == 0u && same);
    free(orig);
    wubu_free(&m);
}

static void test_checkpoint_roundtrip(const WuBuLiveRlCfg *cfg,
                                      const WuBuModel *m)
{
    printf("[Test 5] checkpoint save/load preserves held-out accuracy\n");
    WuBuLiveRlSuite suite;
    memset(&suite, 0, sizeof(suite));
    if (wubu_live_rl_suite_build(&cfg->suite, &suite) != WUBU_LIVE_RL_OK) {
        CHECK(0, "roundtrip suite build");
        return;
    }
    WuBuLiveRlEval ev_a, ev_b;
    int rc_a = wubu_live_rl_evaluate(m, suite.held, suite.n_held, &ev_a);
    const char *path = "/tmp/wubu_live_rl_roundtrip.wubu";
    int src = wubu_live_rl_save_checkpoint(m, path, false);
    WuBuModel m2;
    memset(&m2, 0, sizeof(m2));
    int lrc = wubu_load(&m2, path);
    int rc_b = (lrc == 0) ? wubu_live_rl_evaluate(&m2, suite.held, suite.n_held, &ev_b) : -1;
    CHECK(src == WUBU_LIVE_RL_OK && lrc == 0 && rc_a == WUBU_LIVE_RL_OK &&
          rc_b == WUBU_LIVE_RL_OK, "checkpoint roundtrip runs");
    CHECK(rc_b == WUBU_LIVE_RL_OK && ev_a.n_exact == ev_b.n_exact,
          "roundtrip exact count preserved (%zu vs %zu)", ev_a.n_exact,
          rc_b == WUBU_LIVE_RL_OK ? ev_b.n_exact : 0u);
    if (lrc == 0) wubu_free(&m2);
    remove(path);
    wubu_live_rl_suite_free(&suite);
}

static void emit_json(FILE *f, const LiveFixtures *fx,
                      const WuBuLiveRlStats *st, const WuBuLiveRlCfg *cfg,
                      uint32_t heldout_tasks)
{
    fprintf(f,
            "LIVE_RL_GATE_JSON {"
            "\"schema\":\"wubu.live_rl_gate/1\","
            "\"metrics\":{"
            "\"steps\":%u,\"group_size\":%u,\"rollouts\":%u,"
            "\"heldout_tasks\":%u,\"max_bn2\":%.6f,\"max_kl\":%.6f,"
            "\"mean_kl\":%.6f,\"rollbacks\":%u,"
            "\"heldout_overall_before\":%.6f,\"heldout_overall_after\":%.6f,"
            "\"heldout_math_before\":%.6f,\"heldout_math_after\":%.6f,"
            "\"heldout_code_before\":%.6f,\"heldout_code_after\":%.6f,"
            "\"heldout_os_before\":%.6f,\"heldout_os_after\":%.6f,"
            "\"params_changed\":%llu,\"finite\":%s},"
            "\"fixtures\":{"
            "\"suite_disjoint\":%s,\"verifier_exact\":%s,"
            "\"verifier_reject\":%s,\"os_kernel\":%s,"
            "\"heldout_eval\":%s,\"live_train\":%s,"
            "\"rollback_guard\":%s,\"instability_rollback\":%s}}\n",
            st ? st->steps_done : 0u, cfg ? cfg->group_size : 0u,
            st ? st->rollouts : 0u, heldout_tasks,
            st ? st->max_bn2 : 0.0, st ? st->max_kl : 0.0,
            st ? st->mean_kl : 0.0, st ? st->rollbacks : 0u,
            st ? st->heldout_overall_before : 0.0,
            st ? st->heldout_overall_after : 0.0,
            st ? st->heldout_before[WUBU_LIVE_RL_DOMAIN_MATH] : 0.0,
            st ? st->heldout_after[WUBU_LIVE_RL_DOMAIN_MATH] : 0.0,
            st ? st->heldout_before[WUBU_LIVE_RL_DOMAIN_CODE] : 0.0,
            st ? st->heldout_after[WUBU_LIVE_RL_DOMAIN_CODE] : 0.0,
            st ? st->heldout_before[WUBU_LIVE_RL_DOMAIN_OS] : 0.0,
            st ? st->heldout_after[WUBU_LIVE_RL_DOMAIN_OS] : 0.0,
            st ? (unsigned long long)st->params_changed : 0ull,
            (st && st->finite) ? "true" : "false",
            fx->suite_ok ? "true" : "false",
            fx->verifier_exact_ok ? "true" : "false",
            fx->verifier_reject_ok ? "true" : "false",
            fx->os_kernel_ok ? "true" : "false",
            fx->eval_ok ? "true" : "false",
            fx->live_train_ok ? "true" : "false",
            fx->rollback_guard_ok ? "true" : "false",
            fx->instability_rollback_ok ? "true" : "false");
}

int main(int argc, char **argv)
{
    uint32_t train_tasks = 3u, heldout_tasks = 2u, steps = 4u;
    uint64_t seed = 42u;
    const char *json_out = NULL;
    bool gate = false;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(a, "--gate") == 0) gate = true;
        else if (strcmp(a, "--json-out") == 0 && v) { json_out = v; i++; }
        else if (strcmp(a, "--train-tasks") == 0 && v) {
            (void)parse_u32_flag(v, &train_tasks); i++;
        } else if (strcmp(a, "--heldout-tasks") == 0 && v) {
            (void)parse_u32_flag(v, &heldout_tasks); i++;
        } else if (strcmp(a, "--steps") == 0 && v) {
            (void)parse_u32_flag(v, &steps); i++;
        } else if (strcmp(a, "--seed") == 0 && v) {
            (void)parse_u64_flag(v, &seed); i++;
        }
    }
    (void)gate;

    printf("=== WuBu live verifiable RL test suite ===\n");
    LiveFixtures fx;
    memset(&fx, 0, sizeof(fx));
    test_suite_and_verifiers(&fx);
    test_rollback_guard(&fx);
    test_instability_rollback(&fx);

    /* Run the live trainer once and keep the stats for the JSON report. */
    WuBuLiveRlCfg tcfg;
    wubu_live_rl_default_cfg(&tcfg);
    tcfg.suite.train_per_domain = train_tasks;
    tcfg.suite.heldout_per_domain = heldout_tasks;
    tcfg.suite.operand_max = 6u;
    tcfg.suite.max_digits = 1u;
    tcfg.suite.train_seed = seed ^ 0xC3ull;
    tcfg.suite.heldout_seed = seed ^ 0xD4ull;
    tcfg.steps = steps;
    tcfg.group_size = 2u;
    tcfg.tasks_per_step = 1u;
    tcfg.ppo_epochs = 1u;
    tcfg.eval_every = 1u;
    tcfg.lr = 0.02;
    tcfg.max_bn2 = 1.0;
    tcfg.max_kl = 1.0;
    tcfg.max_drop_pp = 100.0;
    tcfg.seed = seed;

    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    mcfg.n_layers = 1u;
    mcfg.d_model = 32u;
    mcfg.n_heads = 4u;
    mcfg.d_ff = 64u;
    mcfg.ctx_len = 64u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    WuBuLiveRlStats st;
    memset(&st, 0, sizeof(st));
    if (wubu_init(&m, &mcfg, seed) != 0) {
        CHECK(0, "main live model init");
    } else {
        int rc = wubu_live_rl_train(&m, &tcfg, &st);
        CHECK(rc == WUBU_LIVE_RL_OK && st.finite,
              "main live RL run finite (rc=%d)", rc);
        CHECK(st.params_changed > 0u, "main live RL changes parameters");
        CHECK(st.max_bn2 <= tcfg.max_bn2, "main live RL within ball bound");
        fx.live_train_ok = (rc == WUBU_LIVE_RL_OK && st.finite &&
                            st.params_changed > 0u && st.max_bn2 <= tcfg.max_bn2);
        if (json_out) {
            char rep[512];
            snprintf(rep, sizeof(rep), "%s.report.json", json_out);
            int wrc = wubu_live_rl_write_report(rep, &tcfg, &st);
            CHECK(wrc == WUBU_LIVE_RL_OK, "report writer works");
            fx.report_ok = (wrc == WUBU_LIVE_RL_OK);
            remove(rep);
        }
        test_checkpoint_roundtrip(&tcfg, &m);
        wubu_free(&m);
    }
    test_eval_and_training(&fx, train_tasks, heldout_tasks, steps, seed);

    emit_json(stdout, &fx, &st, &tcfg,
              heldout_tasks * WUBU_LIVE_RL_DOMAINS);
    if (json_out) {
        FILE *f = fopen(json_out, "w");
        if (f) {
            emit_json(f, &fx, &st, &tcfg,
                      heldout_tasks * WUBU_LIVE_RL_DOMAINS);
            fclose(f);
        } else {
            fprintf(stderr, "FAIL: cannot write %s\n", json_out);
            g_fail++;
        }
    }
    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

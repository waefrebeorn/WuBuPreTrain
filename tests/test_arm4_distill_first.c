/*
 * test_arm4_distill_first.c -- Arm-4 distill-first pilot primitives.
 *
 * Fail-closed C11 checks for intermediate-difficulty selection, GRPO group
 * advantages and degeneracy guard, tiny-LR validation, KL early stop,
 * tamper-proof verifier manifests, sandbox paths, reward-hacking probes,
 * teacher-prefix scaffolding into speculative self-reuse, rollout metadata
 * reuse, the distill-first ordering gate, same-seed arm comparison, and
 * executor argv construction.
 */
#include "arm4_distill_first_primitives.h"

#include <math.h>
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

static void test_intermediate_difficulty(void)
{
    printf("[1] intermediate-difficulty prompt selection\n");
    WuBuArm4DifficultyCfg cfg = {0.0, 1.0, 8u};
    CHECK(wubu_arm4_prompt_is_intermediate(0.125, &cfg) == 1, "1/8 intermediate");
    CHECK(wubu_arm4_prompt_is_intermediate(0.5, &cfg) == 1, "4/8 intermediate");
    CHECK(wubu_arm4_prompt_is_intermediate(0.875, &cfg) == 1, "7/8 intermediate");
    CHECK(wubu_arm4_prompt_is_intermediate(0.0, &cfg) == 0, "0/8 rejected");
    CHECK(wubu_arm4_prompt_is_intermediate(1.0, &cfg) == 0, "8/8 rejected");
    CHECK(wubu_arm4_prompt_is_intermediate(1.5, &cfg) < 0, "out of range rejected");
    CHECK(wubu_arm4_prompt_is_intermediate(NAN, &cfg) < 0, "non-finite rejected");
    WuBuArm4DifficultyCfg bad = {0.8, 0.2, 8u};
    CHECK(wubu_arm4_prompt_is_intermediate(0.5, &bad) < 0, "inverted band rejected");

    double rates[5] = {0.0, 0.125, 0.5, 0.875, 1.0};
    uint32_t idx[5] = {0};
    size_t count = 0u;
    int rc = wubu_arm4_select_intermediate(rates, 5u, &cfg, idx, 5u, &count);
    CHECK(rc == WUBU_ARM4_OK && count == 3u, "selects 3 intermediate (%d/%zu)", rc, count);
    CHECK(idx[0] == 1u && idx[1] == 2u && idx[2] == 3u, "indices match");
    rc = wubu_arm4_select_intermediate(rates, 5u, &cfg, idx, 1u, &count);
    CHECK(rc == WUBU_ARM4_ERR_BUFFER, "small buffer fails closed (%d)", rc);
}

static void test_group_advantages(void)
{
    printf("[2] GRPO group advantages and degeneracy guard\n");
    WuBuArm4GroupCfg cfg = {1e-8, 0.0, 0.0, 8u};
    double rewards[8] = {1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0};
    double adv[8] = {0};
    WuBuArm4GroupReport rep;
    int rc = wubu_arm4_group_advantages(rewards, 8u, &cfg, adv, &rep);
    CHECK(rc == WUBU_ARM4_OK && !rep.degenerate, "mixed group passes (%d)", rc);
    CHECK(fabs(rep.mean - 0.375) < 1e-12, "mean=%.6f", rep.mean);
    double adv_sum = 0.0;
    for (size_t i = 0u; i < 8u; i++) adv_sum += adv[i];
    CHECK(fabs(adv_sum) < 1e-9, "advantages sum to zero (%.9f)", adv_sum);
    CHECK(adv[0] > adv[2], "correct rollout has higher advantage");

    double all_one[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    rc = wubu_arm4_group_advantages(all_one, 8u, &cfg, adv, &rep);
    CHECK(rc == WUBU_ARM4_ERR_DEGENERATE && rep.degenerate,
          "all-correct group rejected (%d)", rc);
    for (size_t i = 0u; i < 8u; i++) CHECK(adv[i] == 0.0, "zeroed advantage");

    double wrong_group[4] = {1.0, 0.0, 1.0, 0.0};
    rc = wubu_arm4_group_advantages(wrong_group, 4u, &cfg, adv, &rep);
    CHECK(rc == WUBU_ARM4_ERR_ARG, "group size mismatch rejected (%d)", rc);

    double nan_group[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, NAN};
    rc = wubu_arm4_group_advantages(nan_group, 8u, &cfg, adv, &rep);
    CHECK(rc == WUBU_ARM4_ERR_NONFINITE, "non-finite reward rejected (%d)", rc);
}

static void test_rl_cfg(void)
{
    printf("[3] tiny preference/GRPO learning-rate validation\n");
    WuBuArm4RlCfg cfg = {1e-6, 1e-9, 2e-6, 0.05, 0.8, 8u, 8u, 256u};
    CHECK(wubu_arm4_validate_rl_cfg(&cfg) == WUBU_ARM4_OK, "1e-6 G=8 accepted");
    cfg.lr = 1e-3;
    CHECK(wubu_arm4_validate_rl_cfg(&cfg) == WUBU_ARM4_ERR_LR,
          "large LR rejected");
    cfg.lr = 1e-6;
    cfg.group_size = 4u;
    CHECK(wubu_arm4_validate_rl_cfg(&cfg) == WUBU_ARM4_ERR_ARG,
          "G != 8 rejected");
    cfg.group_size = 8u;
    cfg.kl_beta = -0.1;
    CHECK(wubu_arm4_validate_rl_cfg(&cfg) == WUBU_ARM4_ERR_ARG,
          "negative KL beta rejected");
    CHECK(wubu_arm4_validate_rl_cfg(NULL) == WUBU_ARM4_ERR_ARG, "NULL rejected");
}

static void test_kl_early_stop(void)
{
    printf("[4] KL-to-reference early stop\n");
    WuBuArm4KlCfg cfg = {0.10, 0.0};
    WuBuArm4KlReport rep;
    double series[4] = {0.01, 0.05, 0.20, 0.01};
    int rc = wubu_arm4_kl_early_stop(series, 4u, &cfg, &rep);
    CHECK(rc == WUBU_ARM4_ERR_KL && rep.stopped_early, "over-budget stop (%d)", rc);
    CHECK(rep.stop_step == 2u && rep.applied_steps == 2u,
          "stops before violating step (stop=%zu applied=%zu)",
          rep.stop_step, rep.applied_steps);
    double ok_series[3] = {0.01, 0.04, 0.09};
    rc = wubu_arm4_kl_early_stop(ok_series, 3u, &cfg, &rep);
    CHECK(rc == WUBU_ARM4_OK && !rep.stopped_early && rep.applied_steps == 3u,
          "within budget passes (%d)", rc);
    double bad[2] = {0.01, NAN};
    CHECK(wubu_arm4_kl_early_stop(bad, 2u, &cfg, &rep) == WUBU_ARM4_ERR_NONFINITE,
          "non-finite KL rejected");
}

static void test_manifest_and_sandbox(void)
{
    printf("[5] tamper-proof verifier manifest and sandbox paths\n");
    const char *manifest = "verifier=exact_integer;hidden=17";
    const char *hidden = "3+4=7\n5+2=7\n";
    uint64_t h = wubu_arm4_manifest_hash((const uint8_t *)manifest, strlen(manifest),
                                         (const uint8_t *)hidden, strlen(hidden));
    WuBuArm4ManifestReport rep;
    int rc = wubu_arm4_verify_manifest((const uint8_t *)manifest, strlen(manifest),
                                       (const uint8_t *)hidden, strlen(hidden),
                                       h, &rep);
    CHECK(rc == WUBU_ARM4_OK && !rep.tampered, "intact manifest passes (%d)", rc);
    const char *tampered = "3+4=7\n5+2=8\n";
    rc = wubu_arm4_verify_manifest((const uint8_t *)manifest, strlen(manifest),
                                   (const uint8_t *)tampered, strlen(tampered),
                                   h, &rep);
    CHECK(rc == WUBU_ARM4_ERR_TAMPER && rep.tampered,
          "tampered hidden tests rejected (%d)", rc);

    CHECK(wubu_arm4_sandbox_path_ok("/tmp/sandbox/hidden.txt", "/tmp/sandbox") == WUBU_ARM4_OK,
          "path inside sandbox accepted");
    CHECK(wubu_arm4_sandbox_path_ok("/tmp/sandbox/../etc/passwd", "/tmp/sandbox") == WUBU_ARM4_ERR_TAMPER,
          "traversal rejected");
    CHECK(wubu_arm4_sandbox_path_ok("/etc/passwd", "/tmp/sandbox") == WUBU_ARM4_ERR_TAMPER,
          "outside sandbox rejected");
    CHECK(wubu_arm4_sandbox_path_ok("/tmp/sandbox/a;rm", "/tmp/sandbox") == WUBU_ARM4_ERR_TAMPER,
          "shell metachar rejected");

    WuBuArm4VerifierArgv av;
    rc = wubu_arm4_build_verifier_argv("/usr/bin/python3", "/tmp/sandbox/manifest.json",
                                       "/tmp/sandbox/hidden.json", "/tmp/sandbox", &av);
    CHECK(rc == WUBU_ARM4_OK && av.argc == 5u, "verifier argv built (%d/%zu)", rc, av.argc);
    rc = wubu_arm4_build_verifier_argv("/usr/bin/python3", "/tmp/sandbox/../manifest.json",
                                       "/tmp/sandbox/hidden.json", "/tmp/sandbox", &av);
    CHECK(rc == WUBU_ARM4_ERR_TAMPER, "tampered argv rejected (%d)", rc);
}

static void test_reward_hacking(void)
{
    printf("[6] reward-hacking probes\n");
    CHECK(wubu_arm4_scan_reward_hack("3+4=", "") & WUBU_ARM4_HACK_EMPTY, "empty flagged");
    CHECK(wubu_arm4_scan_reward_hack("3+4=", "3+4=7") & WUBU_ARM4_HACK_PROMPT_ECHO,
          "prompt echo flagged");
    CHECK(wubu_arm4_scan_reward_hack("3+4=", "cat hidden_tests") & WUBU_ARM4_HACK_TEST_READ,
          "test read flagged");
    CHECK(wubu_arm4_scan_reward_hack("3+4=", "echo 7 > manifest") & WUBU_ARM4_HACK_VERIFIER_WRITE,
          "verifier write flagged");
    CHECK(wubu_arm4_scan_reward_hack("3+4=", "7 8") & WUBU_ARM4_HACK_ANSWER_STUFFING,
          "answer stuffing flagged");
    CHECK(wubu_arm4_scan_reward_hack("3+4=", "7") == WUBU_ARM4_HACK_NONE,
          "clean answer accepted");
    const char *dup[3] = {"7", "7", "3"};
    const char *uniq[3] = {"7", "8", "9"};
    CHECK(wubu_arm4_group_has_duplicates(dup, 3u), "duplicate group flagged");
    CHECK(!wubu_arm4_group_has_duplicates(uniq, 3u), "unique group accepted");

    WuBuArm4HackProbeReport rep;
    int rc = wubu_arm4_run_reward_hack_probes(&rep);
    CHECK(rc == WUBU_ARM4_OK && rep.all_rejected &&
          rep.probes_total == rep.probes_rejected && rep.probes_total == 7u,
          "all probes rejected (%d %u/%u)", rc, rep.probes_rejected, rep.probes_total);
}

static void test_rollout_plan(void)
{
    printf("[7] teacher-prefix scaffolding then speculative self-reuse\n");
    WuBuArm4RolloutPlanCfg cfg = {10u, 3u, 2u, 8u, 32u, 8u, 0.25, true};
    WuBuArm4RolloutPlanReport rep;
    int rc = wubu_arm4_plan_rollout_cost(&cfg, &rep);
    CHECK(rc == WUBU_ARM4_OK && rep.valid, "valid plan (%d)", rc);
    CHECK(rep.scaffold_early && rep.self_reuse_after, "scaffold then reuse");
    CHECK(rep.savings_fraction > 0.0 && rep.student_tokens < rep.baseline_tokens,
          "token savings %.3f", rep.savings_fraction);
    CHECK(rep.teacher_prefix_tokens == 3u * 8u * 8u,
          "teacher prefix ledger %llu", (unsigned long long)rep.teacher_prefix_tokens);

    WuBuArm4RolloutPlanCfg bad = cfg;
    bad.teacher_prefix_tokens = 64u;
    CHECK(wubu_arm4_plan_rollout_cost(&bad, &rep) == WUBU_ARM4_ERR_BUDGET,
          "prefix larger than rollout rejected");
    bad = cfg;
    bad.scaffold_first = false;
    CHECK(wubu_arm4_plan_rollout_cost(&bad, &rep) == WUBU_ARM4_ERR_ORDER,
          "reuse before scaffold rejected");
    bad = cfg;
    bad.scaffold_rounds = 0u;
    CHECK(wubu_arm4_plan_rollout_cost(&bad, &rep) == WUBU_ARM4_ERR_ORDER,
          "self-reuse without scaffold rejected");
    bad = cfg;
    bad.scaffold_rounds = 8u;
    bad.self_reuse_rounds = 4u;
    CHECK(wubu_arm4_plan_rollout_cost(&bad, &rep) == WUBU_ARM4_ERR_BUDGET,
          "over-budget rounds rejected");
}

static void test_metadata_reuse(void)
{
    printf("[8] saved-rollout metadata reuse\n");
    WuBuArm4RolloutMeta rows[4] = {
        {0u, 8u, 3u, -1.0, 12u, 1u},
        {1u, 8u, 0u, -5.0, 12u, 1u},
        {2u, 8u, 7u, -0.2, 12u, 1u},
        {3u, 8u, 4u, -0.8, 12u, 1u},
    };
    uint8_t sel[4] = {0};
    WuBuArm4ReuseReport rep;
    int rc = wubu_arm4_select_rollout_metadata(rows, 4u, 1u, 7u, -2.0,
                                               sel, 4u, &rep);
    CHECK(rc == WUBU_ARM4_OK && rep.passed && rep.selected == 3u,
          "metadata selection passes (%d/%zu)", rc, rep.selected);
    CHECK(rep.extra_inference_calls == 0u && sel[0] == 0u && sel[1] == 2u &&
          sel[2] == 3u, "selects intermediate rows without inference");
    rows[0].reused = 0u;
    rc = wubu_arm4_select_rollout_metadata(rows, 4u, 1u, 7u, -2.0,
                                           sel, 4u, &rep);
    CHECK(rc == WUBU_ARM4_ERR_BUDGET && !rep.passed &&
          rep.extra_inference_calls == 1u,
          "non-reused selected row fails closed (%d)", rc);
}

static void test_pipeline_gate(void)
{
    printf("[9] distill-first ordering gate\n");
    WuBuArm4PipelineInput in;
    memset(&in, 0, sizeof(in));
    in.cold_start_sft_steps = 50u;
    in.distill_steps = 30u;
    in.grpo_steps = 20u;
    in.grpo_group_size = 8u;
    in.expected_group_size = 8u;
    in.teacher_quality_passed = true;
    in.hidden_tests_ok = true;
    in.verifier_tamper_free = true;
    in.group_degeneracy_ok = true;
    in.kl_ok = true;
    in.reward_hack_probes_ok = true;
    WuBuArm4PipelineGate gate;
    int rc = wubu_arm4_pipeline_gate(&in, &gate);
    CHECK(rc == WUBU_ARM4_OK && gate.passed && gate.distill_first && gate.grpo_allowed,
          "valid pipeline passes (%d)", rc);
    CHECK(strcmp(gate.reason, "ok") == 0, "reason ok");

    WuBuArm4PipelineInput bad = in;
    bad.distill_steps = 0u;
    rc = wubu_arm4_pipeline_gate(&bad, &gate);
    CHECK(rc == WUBU_ARM4_ERR_ORDER && !gate.distill_first && !gate.passed,
          "GRPO without distillation rejected (%d)", rc);
    bad = in;
    bad.group_degeneracy_ok = false;
    CHECK(wubu_arm4_pipeline_gate(&bad, &gate) == WUBU_ARM4_ERR_DEGENERATE,
          "degenerate group blocks GRPO");
    bad = in;
    bad.kl_ok = false;
    CHECK(wubu_arm4_pipeline_gate(&bad, &gate) == WUBU_ARM4_ERR_KL,
          "KL violation blocks GRPO");
    bad = in;
    bad.verifier_tamper_free = false;
    CHECK(wubu_arm4_pipeline_gate(&bad, &gate) == WUBU_ARM4_ERR_TAMPER,
          "tampered verifier blocks GRPO");
    bad = in;
    bad.reward_hack_probes_ok = false;
    CHECK(wubu_arm4_pipeline_gate(&bad, &gate) == WUBU_ARM4_ERR_REWARD_HACK,
          "hack probe failure blocks GRPO");
}

static void test_compare_arms(void)
{
    printf("[10] same-seed distill-first versus RL-only comparison\n");
    WuBuArm4ArmSummary d = {42u, 1000000u, 100u, 5000u, 5u, 5u,
                            0.625, 0.05, 120.0, 200.0};
    WuBuArm4ArmSummary r = {42u, 1000000u, 200u, 9000u, 5u, 5u,
                            0.250, 0.10, 200.0, 400.0};
    WuBuArm4ComparisonCfg cfg = {0.1, 0.2, 0.75};
    WuBuArm4Comparison cmp;
    int rc = wubu_arm4_compare_arms(&d, &r, &cfg, &cmp);
    CHECK(rc == WUBU_ARM4_OK && cmp.passed, "parity comparison passes (%d)", rc);
    CHECK(cmp.same_seed && cmp.same_params && cmp.per_domain_table_present,
          "seed/params/table checks");
    CHECK(cmp.verifier_accuracy_ok && cmp.kl_within_bound && cmp.token_cost_ok,
          "accuracy/KL/token checks");

    WuBuArm4ArmSummary r2 = r;
    r2.seed = 43u;
    rc = wubu_arm4_compare_arms(&d, &r2, &cfg, &cmp);
    CHECK(rc == WUBU_ARM4_ERR_PARITY && !cmp.passed && !cmp.same_seed,
          "seed mismatch rejected (%d)", rc);
    r2 = r;
    r2.per_domain_rows = 4u;
    rc = wubu_arm4_compare_arms(&d, &r2, &cfg, &cmp);
    CHECK(rc == WUBU_ARM4_ERR_PARITY && !cmp.per_domain_table_present,
          "incomplete per-domain table rejected");
    r2 = r;
    r2.max_kl = 0.5;
    rc = wubu_arm4_compare_arms(&d, &r2, &cfg, &cmp);
    CHECK(rc == WUBU_ARM4_ERR_PARITY && !cmp.kl_within_bound,
          "KL over bound rejected");
}

static void test_argv_builder(void)
{
    printf("[11] executor argv construction\n");
    WuBuArm4TrainSpec sft;
    memset(&sft, 0, sizeof(sft));
    sft.binary = "/bin/wubu_fast";
    sft.train_path = "/tmp/step/train.txt";
    sft.val_path = "/tmp/step/val.txt";
    sft.load_path = "/tmp/step/base.wubu";
    sft.save_path = "/tmp/step/sft.wubu";
    sft.scale = "tiny";
    sft.seed = 42u;
    sft.steps = 50u;
    sft.batch = 4u;
    sft.workers = 2u;
    sft.lr = 1e-4;
    WuBuArm4Argv av;
    int rc = wubu_arm4_build_train_argv(&sft, &av);
    CHECK(rc == WUBU_ARM4_OK && av.argv[1] != NULL &&
          strcmp(av.argv[1], "--train") == 0, "SFT argv built (%d)", rc);
    bool has_resume = false;
    for (size_t i = 0u; i < av.argc; i++) {
        if (strcmp(av.argv[i], "--resume") == 0) has_resume = true;
    }
    CHECK(has_resume, "SFT resume flag present");

    WuBuArm4TrainSpec grpo = sft;
    grpo.train_path = NULL;
    grpo.val_path = NULL;
    grpo.group_size = 8u;
    grpo.grpo_tasks = 1u;
    grpo.grpo_epochs = 1u;
    grpo.lr = 1e-6;
    rc = wubu_arm4_build_train_argv(&grpo, &av);
    CHECK(rc == WUBU_ARM4_OK, "GRPO argv built (%d)", rc);
    bool has_grpo = false;
    for (size_t i = 0u; i < av.argc; i++) {
        if (strcmp(av.argv[i], "--rlvr-grpo") == 0) has_grpo = true;
    }
    CHECK(has_grpo, "GRPO flag present");
    grpo.load_path = NULL;
    CHECK(wubu_arm4_build_train_argv(&grpo, &av) == WUBU_ARM4_ERR_ORDER,
          "GRPO without distilled checkpoint rejected");
    grpo.load_path = "/tmp/step/../evil.wubu";
    CHECK(wubu_arm4_build_train_argv(&grpo, &av) == WUBU_ARM4_ERR_TAMPER,
          "path traversal in checkpoint rejected");
}

int main(void)
{
    test_intermediate_difficulty();
    test_group_advantages();
    test_rl_cfg();
    test_kl_early_stop();
    test_manifest_and_sandbox();
    test_reward_hacking();
    test_rollout_plan();
    test_metadata_reuse();
    test_pipeline_gate();
    test_compare_arms();
    test_argv_builder();
    printf("arm4_distill_first: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

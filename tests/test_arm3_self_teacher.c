/*
 * test_arm3_self_teacher.c -- Arm-3 privileged self-teacher primitives.
 *
 * Fail-closed C11 checks for scoring, teacher-quality gate, real/synthetic
 * composition, collapse detection, compute-split ledger, saved-rollout reuse
 * versus canonical distillation, and executor argv construction.
 */
#include "arm3_self_teacher_primitives.h"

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

static void test_oracle_better_positions(void)
{
    printf("[1] oracle-better teacher position gate\n");
    WuBuArm3PositionScore better = {2.0, 1.0, 0.1};
    WuBuArm3PositionScore tie = {1.0, 1.0, 0.0};
    WuBuArm3PositionScore within_margin = {1.05, 1.0, 0.1};
    WuBuArm3PositionScore nonfinite = {2.0, NAN, 0.0};
    WuBuArm3PositionScore negative = {2.0, 1.0, -0.1};
    CHECK(wubu_arm3_position_oracle_better(&better), "teacher beats student");
    CHECK(!wubu_arm3_position_oracle_better(&tie), "tie rejected");
    CHECK(!wubu_arm3_position_oracle_better(&within_margin), "within-margin rejected");
    CHECK(!wubu_arm3_position_oracle_better(&nonfinite), "non-finite rejected");
    CHECK(!wubu_arm3_position_oracle_better(&negative), "negative margin rejected");
    CHECK(!wubu_arm3_position_oracle_better(NULL), "NULL rejected");

    WuBuArm3PositionScore scores[3] = {
        {2.0, 1.0, 0.1},
        {1.0, 1.0, 0.0},
        {3.0, 1.5, 0.1},
    };
    int32_t indices[3] = {0};
    size_t count = 0;
    int rc = wubu_arm3_keep_oracle_better_positions(scores, 3, indices, 3, &count);
    CHECK(rc == WUBU_ARM3_OK, "keep positions succeeds (%d)", rc);
    CHECK(count == 2u && indices[0] == 0 && indices[1] == 2,
          "keeps indices 0 and 2 (count=%zu)", count);
    rc = wubu_arm3_keep_oracle_better_positions(scores, 3, indices, 1, &count);
    CHECK(rc == WUBU_ARM3_ERR_BUFFER, "small output buffer fails closed (%d)", rc);
}

static void test_teacher_quality_gate(void)
{
    printf("[2] teacher-quality gate\n");
    WuBuArm3PositionScore scores[4] = {
        {2.0, 1.0, 0.0},
        {2.0, 1.2, 0.0},
        {2.0, 2.0, 0.0},
        {2.0, 2.5, 0.0},
    };
    WuBuArm3TeacherQuality q;
    int rc = wubu_arm3_teacher_quality_gate(scores, 4, 0.25, 0.25, &q);
    CHECK(rc == WUBU_ARM3_OK && q.passed, "passes when teacher improves enough (%d)", rc);
    CHECK(q.kept == 2u && q.positions == 4u, "kept count=%zu", q.kept);
    rc = wubu_arm3_teacher_quality_gate(scores, 4, 1.5, 0.25, &q);
    CHECK(rc == WUBU_ARM3_ERR_TEACHER_QUALITY && !q.passed,
          "fails when mean improvement too small (%d)", rc);
    rc = wubu_arm3_teacher_quality_gate(scores, 4, 0.25, 1.0, &q);
    CHECK(rc == WUBU_ARM3_ERR_TEACHER_QUALITY && !q.passed,
          "fails when keep fraction too small (%d)", rc);
    CHECK(wubu_arm3_teacher_quality_gate(NULL, 0, 0.0, 0.0, &q) != WUBU_ARM3_OK,
          "empty positions fail closed");
}

static void test_mix_composition(void)
{
    printf("[3] real/synthetic composition with real-data floor\n");
    WuBuArm3MixReport r;
    WuBuArm3MixConfig cfg = {8000, 2000, 0.75, 0.25};
    int rc = wubu_arm3_compose_mix(&cfg, &r);
    CHECK(rc == WUBU_ARM3_OK && r.valid, "20%% synthetic with 75%% floor passes (%d)", rc);
    CHECK(fabs(r.synthetic_fraction - 0.2) < 1e-9, "synthetic fraction=%.4f",
          r.synthetic_fraction);
    cfg.synthetic_tokens = 4000;
    cfg.real_tokens = 6000;
    rc = wubu_arm3_compose_mix(&cfg, &r);
    CHECK(rc == WUBU_ARM3_ERR_FLOOR && !r.valid, "floor violation fails closed (%d)", rc);
    cfg.real_floor = 0.50;
    cfg.real_tokens = 8000;
    cfg.synthetic_tokens = 4000;
    rc = wubu_arm3_compose_mix(&cfg, &r);
    CHECK(rc == WUBU_ARM3_ERR_SYNTH_FRACTION && !r.valid,
          "synthetic cap violation fails closed (%d)", rc);
    cfg.real_floor = 0.75;
    cfg.real_tokens = 0;
    cfg.synthetic_tokens = 100;
    rc = wubu_arm3_compose_mix(&cfg, &r);
    CHECK(rc == WUBU_ARM3_ERR_FLOOR && !r.valid, "zero real floor fails closed (%d)", rc);
    cfg.real_tokens = 0;
    cfg.synthetic_tokens = 0;
    CHECK(wubu_arm3_compose_mix(&cfg, &r) != WUBU_ARM3_OK, "empty mix rejected");
}

static void test_collapse_detector(void)
{
    printf("[4] collapse detector on synthetic fraction\n");
    WuBuArm3CollapseConfig cfg = {4u, 64u, 0.02, 0.60, 1.0};
    WuBuArm3CollapseReport r;
    const char *diverse =
        "The hyperbolic curriculum samples varied domains and preserves a real-data floor. "
        "Teacher rollouts are filtered by oracle-better positions before composition; "
        "diversity checks reject repeated n-grams and low-entropy synthetic loops.";
    int rc = wubu_arm3_collapse_detect((const uint8_t *)diverse, strlen(diverse), &cfg, &r);
    CHECK(rc == WUBU_ARM3_OK && !r.collapsed, "diverse text passes (%d)", rc);
    CHECK(r.unique_bigram_ratio > 0.05 && r.byte_entropy > 1.0,
          "diversity metrics finite (bigram=%.3f entropy=%.2f)",
          r.unique_bigram_ratio, r.byte_entropy);

    char repeated[512];
    for (size_t i = 0u; i < sizeof(repeated); i++) repeated[i] = 'a';
    rc = wubu_arm3_collapse_detect((const uint8_t *)repeated, sizeof(repeated), &cfg, &r);
    CHECK(rc == WUBU_ARM3_ERR_COLLAPSE && r.collapsed,
          "constant-byte collapse detected (%d)", rc);

    const char *short_text = "tiny";
    rc = wubu_arm3_collapse_detect((const uint8_t *)short_text, strlen(short_text), &cfg, &r);
    CHECK(rc == WUBU_ARM3_ERR_COLLAPSE && r.collapsed,
          "short synthetic fraction fails closed (%d)", rc);
}

static void test_ledger(void)
{
    printf("[5] compute-split ledger picks distillation only when favored\n");
    WuBuArm3Ledger ledger;
    WuBuArm3LedgerInput in;
    memset(&in, 0, sizeof(in));
    in.teacher_steps = 1200;
    in.student_steps = 400;
    in.max_teacher_student_ratio = 4.0;
    in.teacher_reuse_count = 2;
    in.teacher_quality_passed = true;
    in.collapse_ok = true;
    in.synthetic_mix_ok = true;
    in.generation_calls = 40;
    in.rollout_reuse_calls = 40;
    in.rollout_reuse_inference_calls = 0;
    int rc = wubu_arm3_ledger_decide(&in, &ledger);
    CHECK(rc == WUBU_ARM3_OK && ledger.distillation_chosen,
          "ratio 3.0 under cap chooses distillation (%s)", ledger.reason);
    CHECK(fabs(ledger.teacher_student_ratio - 3.0) < 1e-9, "ratio=%.2f",
          ledger.teacher_student_ratio);
    CHECK(ledger.teacher_reuse_count == 2u, "teacher reuse recorded");
    CHECK(ledger.total_inference_calls == 80u, "inference ledger=%llu",
          (unsigned long long)ledger.total_inference_calls);

    in.max_teacher_student_ratio = 2.0;
    rc = wubu_arm3_ledger_decide(&in, &ledger);
    CHECK(rc == WUBU_ARM3_OK && !ledger.distillation_chosen &&
          strcmp(ledger.reason, "compute_split_unfavorable") == 0,
          "unfavorable split refuses distillation (%s)", ledger.reason);
    in.max_teacher_student_ratio = 4.0;
    in.teacher_quality_passed = false;
    rc = wubu_arm3_ledger_decide(&in, &ledger);
    CHECK(rc == WUBU_ARM3_OK && !ledger.distillation_chosen &&
          strcmp(ledger.reason, "teacher_quality_failed") == 0,
          "failed teacher quality blocks distillation (%s)", ledger.reason);
    in.teacher_quality_passed = true;
    in.teacher_reuse_count = 0;
    rc = wubu_arm3_ledger_decide(&in, &ledger);
    CHECK(rc == WUBU_ARM3_OK && !ledger.distillation_chosen,
          "zero teacher reuse blocks distillation");
    in.teacher_reuse_count = 1;
    in.collapse_ok = false;
    rc = wubu_arm3_ledger_decide(&in, &ledger);
    CHECK(rc == WUBU_ARM3_OK && !ledger.distillation_chosen &&
          strcmp(ledger.reason, "collapse_detected") == 0,
          "collapse blocks distillation (%s)", ledger.reason);
}

static void test_rollout_reuse(void)
{
    printf("[6] saved-rollout reuse matches canonical distillation at zero inference cost\n");
    WuBuArm3Rollout rollouts[4] = {
        {0.9, -0.5, 1u},
        {0.5, -1.0, 0u},
        {0.8, -0.4, 1u},
        {0.2, -2.0, 0u},
    };
    uint8_t selected[4] = {0};
    WuBuArm3RolloutReuse rep;
    int rc = wubu_arm3_rollout_reuse_select(rollouts, 4, 0.75, -0.75,
                                            selected, 4, &rep);
    CHECK(rc == WUBU_ARM3_OK, "reuse select succeeds (%d)", rc);
    CHECK(rep.selected == 2u && rep.extra_inference_calls == 0u,
          "reuse selects 2 at zero cost (selected=%zu cost=%llu)",
          rep.selected, (unsigned long long)rep.extra_inference_calls);

    uint8_t canon[4] = {0};
    WuBuArm3RolloutReuse canon_rep;
    rc = wubu_arm3_canonical_distill_select(rollouts, 4, 0.75, -0.75,
                                            canon, 4, &canon_rep);
    CHECK(rc == WUBU_ARM3_OK && memcmp(selected, canon, 4) == 0,
          "canonical selection agrees with saved-rollout reuse (%d)", rc);

    rc = wubu_arm3_rollout_reuse_gate(rollouts, 4, 0.75, -0.75, 1.0, &rep);
    CHECK(rc == WUBU_ARM3_OK && rep.passed, "reuse gate passes at accuracy 1.0 (%d)", rc);
    CHECK(rep.agreements == 4u, "agreements=%zu", rep.agreements);
    CHECK(fabs(rep.accuracy - 1.0) < 1e-9, "rollout-reuse accuracy=%.3f", rep.accuracy);

    rollouts[0].mean_logp = NAN;
    rc = wubu_arm3_rollout_reuse_select(rollouts, 4, 0.75, -0.75,
                                        selected, 4, &rep);
    CHECK(rc == WUBU_ARM3_ERR_NONFINITE, "non-finite rollout rejected (%d)", rc);
}

static void test_executor_argv(void)
{
    printf("[7] executor argv fail-closed construction\n");
    WuBuArm3TrainSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.binary = "./wubu_fast";
    spec.train_path = "train.txt";
    spec.val_path = "val.txt";
    spec.scale = "tiny";
    spec.save_path = "out.wubu";
    spec.seed = 42;
    spec.steps = 400;
    spec.batch = 4;
    spec.workers = 2;
    WuBuArm3Argv argv;
    int rc = wubu_arm3_build_train_argv(&spec, &argv);
    CHECK(rc == WUBU_ARM3_OK, "argv builds (%d)", rc);
    CHECK(argv.argc >= 16u && argv.argv[0] &&
          strcmp(argv.argv[0], "./wubu_fast") == 0, "argv[0] is binary");
    int has_train = 0, has_steps = 0, has_seed = 0, has_resume = 0;
    for (size_t i = 0u; i < argv.argc; i++) {
        if (strcmp(argv.argv[i], "--train") == 0) has_train = 1;
        if (strcmp(argv.argv[i], "--steps") == 0) has_steps = 1;
        if (strcmp(argv.argv[i], "--seed") == 0) has_seed = 1;
        if (strcmp(argv.argv[i], "--resume") == 0) has_resume = 1;
    }
    CHECK(has_train && has_steps && has_seed, "required flags present");
    CHECK(!has_resume, "no resume flag without a resume path");

    spec.resume_path = "prev.wubu";
    spec.allow_resume = false;
    rc = wubu_arm3_build_train_argv(&spec, &argv);
    CHECK(rc == WUBU_ARM3_ERR_FORBIDDEN, "resume without permission fails closed (%d)", rc);
    spec.allow_resume = true;
    rc = wubu_arm3_build_train_argv(&spec, &argv);
    CHECK(rc == WUBU_ARM3_OK, "resume allowed when requested (%d)", rc);

    spec.steps = 0u;
    CHECK(wubu_arm3_build_train_argv(&spec, &argv) == WUBU_ARM3_ERR_ARG,
          "zero steps rejected");
    spec.steps = 400u;
    spec.binary = NULL;
    CHECK(wubu_arm3_build_train_argv(&spec, &argv) == WUBU_ARM3_ERR_ARG,
          "missing binary rejected");
}

int main(void)
{
    test_oracle_better_positions();
    test_teacher_quality_gate();
    test_mix_composition();
    test_collapse_detector();
    test_ledger();
    test_rollout_reuse();
    test_executor_argv();
    if (g_fail != 0) {
        fprintf(stderr, "test_arm3_self_teacher: %d failed, %d passed\n", g_fail, g_pass);
        return 1;
    }
    printf("test_arm3_self_teacher: OK (%d checks)\n", g_pass);
    return 0;
}

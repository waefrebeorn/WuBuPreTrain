/*
 * test_wizard_self_teacher.c -- privileged self-teacher regression tests.
 *
 * Strict C11 unit suite (also exercised under ASan+UBSan+LSan):
 *   - the privileged feedback view never leaks into student-visible bytes
 *     (overlapping buffers and marker/feedback content are both rejected)
 *   - truncated and reasoning-only trajectories are dropped before the
 *     distillation batch and counted
 *   - the distillation weight is driven by the measured outcome advantage
 *     (ignoring the advantage would make the weights collapse)
 *   - a short full run reports finite before/after held-out BPC, zero
 *     feedback leakage, and passes the interior-ball guard
 *   - a byte that the student sampled itself is not a privileged-feedback
 *     leak (the marker is a legal vocabulary symbol), while a marker that
 *     really sits in the externally supplied prompt is a leak and aborts
 */
#include "wubu_wizard_distill.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static void test_defaults(void)
{
    printf("[1] privileged self-teacher config defaults\n");
    WuBuWizardSelfTeacherConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    wubu_wizard_self_teacher_default_cfg(&cfg);
    CHECK(cfg.distill_steps >= 1u, "default distill_steps=%zu", cfg.distill_steps);
    CHECK(cfg.batch_size >= 1u, "default batch_size=%u", cfg.batch_size);
    CHECK(cfg.max_trajectory_tokens >= 2u, "default max_trajectory_tokens=%u",
          cfg.max_trajectory_tokens);
    CHECK(cfg.feedback_tokens >= 1u, "default feedback_tokens=%u",
          cfg.feedback_tokens);
    CHECK(cfg.outcome_weight_scale > 0.0, "default outcome_weight_scale=%.3f",
          cfg.outcome_weight_scale);
    CHECK(cfg.outcome_weight_max >= cfg.outcome_weight_min,
          "default weight bounds ordered");
}

static void test_view_isolation(void)
{
    printf("[2] privileged feedback stays isolated from the student view\n");
    WuBuWizardSelfTeacherConfig cfg;
    wubu_wizard_self_teacher_default_cfg(&cfg);

    uint8_t prompt[8] = { 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' };
    uint8_t feedback[4] = { 'z', 'y', 'x', 'w' };
    uint8_t student_view[64];
    uint8_t teacher_view[64];
    memset(student_view, 0xAA, sizeof(student_view));
    memset(teacher_view, 0xAA, sizeof(teacher_view));

    uint64_t sd = 0u, td = 0u;
    WuBuWizardFeedbackIsolation iso = WUBU_WIZARD_FEEDBACK_LEAK_CONTENT;
    size_t slen = 0u, tlen = 0u;
    int rc = wubu_wizard_self_teacher_build_views(
        &cfg, prompt, sizeof(prompt), feedback, sizeof(feedback),
        student_view, sizeof(student_view), &slen,
        teacher_view, sizeof(teacher_view), &tlen, &sd, &td, &iso);
    CHECK(rc == 0, "build_views succeeds");
    CHECK(iso == WUBU_WIZARD_FEEDBACK_ISOLATED, "views are isolated (%d)", (int)iso);
    CHECK(slen == sizeof(prompt), "student view is prompt-only (%zu)", slen);
    CHECK(memcmp(student_view, prompt, sizeof(prompt)) == 0,
          "student view bytes == prompt");
    CHECK(memchr(student_view, cfg.privileged_marker, slen) == NULL,
          "student view has no privileged marker");
    CHECK(tlen == 1u + sizeof(feedback) + sizeof(prompt),
          "teacher view holds marker+feedback+prompt (%zu)", tlen);
    CHECK(teacher_view[0] == cfg.privileged_marker,
          "teacher view starts with the privileged marker");
    CHECK(memcmp(teacher_view + 1u, feedback, sizeof(feedback)) == 0,
          "teacher view carries the feedback span");
    CHECK(sd != td, "student/teacher view digests differ");

    /* Overlapping storage is rejected (fail closed). */
    uint8_t shared[128];
    iso = WUBU_WIZARD_FEEDBACK_ISOLATED;
    rc = wubu_wizard_self_teacher_build_views(
        &cfg, prompt, sizeof(prompt), feedback, sizeof(feedback),
        shared, sizeof(shared), &slen,
        shared, sizeof(shared), &tlen, &sd, &td, &iso);
    CHECK(rc == 0 && iso == WUBU_WIZARD_FEEDBACK_LEAK_OVERLAP,
          "overlapping views flagged as a leak (iso=%d)", (int)iso);

    /* A prompt that already contains the privileged marker is rejected. */
    uint8_t tainted[8];
    memcpy(tainted, prompt, sizeof(prompt));
    tainted[2] = cfg.privileged_marker;
    iso = WUBU_WIZARD_FEEDBACK_ISOLATED;
    rc = wubu_wizard_self_teacher_build_views(
        &cfg, tainted, sizeof(tainted), feedback, sizeof(feedback),
        student_view, sizeof(student_view), &slen,
        teacher_view, sizeof(teacher_view), &tlen, &sd, &td, &iso);
    CHECK(rc == 0 && iso == WUBU_WIZARD_FEEDBACK_LEAK_CONTENT,
          "marker in student-visible bytes flagged as a leak (iso=%d)", (int)iso);
}

static void test_trajectory_rejection(void)
{
    printf("[3] truncated / reasoning-only trajectories are rejected\n");
    WuBuWizardSelfTeacherConfig cfg;
    wubu_wizard_self_teacher_default_cfg(&cfg);
    cfg.max_trajectory_tokens = 4u;
    cfg.min_outcome_tokens = 2u;
    cfg.outcome_terminator = (uint8_t)' ';

    const uint8_t accepted[3] = { 'a', 'b', ' ' };
    const uint8_t truncated_cap[4] = { 'a', 'b', 'c', 'd' };
    const uint8_t truncated_no_term[3] = { 'a', 'b', 'c' };
    const uint8_t reasoning_only[2] = { ' ', ' ' };
    const uint8_t short_answer[2] = { 'a', ' ' };

    CHECK(wubu_wizard_self_teacher_classify_trajectory(
              &cfg, accepted, sizeof(accepted), false) ==
          WUBU_WIZARD_TRAJECTORY_ACCEPTED, "complete trajectory accepted");
    CHECK(wubu_wizard_self_teacher_classify_trajectory(
              &cfg, truncated_cap, sizeof(truncated_cap), true) ==
          WUBU_WIZARD_TRAJECTORY_TRUNCATED, "length-cap trajectory rejected");
    CHECK(wubu_wizard_self_teacher_classify_trajectory(
              &cfg, truncated_no_term, sizeof(truncated_no_term), false) ==
          WUBU_WIZARD_TRAJECTORY_TRUNCATED, "missing terminator rejected");
    CHECK(wubu_wizard_self_teacher_classify_trajectory(
              &cfg, reasoning_only, sizeof(reasoning_only), false) ==
          WUBU_WIZARD_TRAJECTORY_REASONING_ONLY,
          "whitespace-only reasoning rejected");
    CHECK(wubu_wizard_self_teacher_classify_trajectory(
              &cfg, short_answer, sizeof(short_answer), false) ==
          WUBU_WIZARD_TRAJECTORY_REASONING_ONLY,
          "short answer rejected as reasoning-only");
}

static void test_outcome_weight(void)
{
    printf("[4] distillation weight scales with measured outcome advantage\n");
    WuBuWizardSelfTeacherConfig cfg;
    wubu_wizard_self_teacher_default_cfg(&cfg);

    double w_hi = 0.0, w_lo = 0.0;
    CHECK(wubu_wizard_self_teacher_outcome_weight(&cfg, 2.0, &w_hi) == 0,
          "positive advantage weight computed");
    CHECK(wubu_wizard_self_teacher_outcome_weight(&cfg, -2.0, &w_lo) == 0,
          "negative advantage weight computed");
    CHECK(w_hi > w_lo, "higher outcome advantage gets a larger weight (%.4f > %.4f)",
          w_hi, w_lo);
    double expected_hi = cfg.outcome_weight_base + cfg.outcome_weight_scale * 2.0;
    if (expected_hi > cfg.outcome_weight_max) expected_hi = cfg.outcome_weight_max;
    CHECK(fabs(w_hi - expected_hi) < 1e-12,
          "weight follows base + scale*advantage (%.4f)", w_hi);
    CHECK(w_hi <= cfg.outcome_weight_max && w_lo >= cfg.outcome_weight_min,
          "weights clamped to configured bounds");

    WuBuWizardSelfTeacherConfig flat = cfg;
    flat.outcome_weight_scale = 0.0;
    CHECK(wubu_wizard_self_teacher_outcome_weight(&flat, 2.0, &w_hi) == 0 &&
          wubu_wizard_self_teacher_outcome_weight(&flat, -2.0, &w_lo) == 0,
          "zero scale weights computed");
    CHECK(w_hi == w_lo, "zero scale collapses the outcome weight (ignored)");

    CHECK(wubu_wizard_self_teacher_outcome_weight(&cfg, NAN, &w_hi) != 0,
          "non-finite advantage rejected");

    const uint8_t traj[3] = { 'a', 'b', ' ' };
    const uint8_t oracle[3] = { 'a', 'x', ' ' };
    double score = wubu_wizard_self_teacher_outcome_score(traj, sizeof(traj),
                                                          oracle, sizeof(oracle));
    CHECK(isfinite(score) && score >= -1.0 && score <= 1.0,
          "outcome score bounded in [-1,1] (%.4f)", score);
}

static void test_teacher_gate(void)
{
    printf("[5] teacher-quality gate accepts only verified teacher wins\n");
    WuBuWizardSelfTeacherConfig cfg;
    wubu_wizard_self_teacher_default_cfg(&cfg);
    CHECK(cfg.teacher_gate_margin == 0.0,
          "default teacher_gate_margin collapses to strict improvement (%.4f)",
          cfg.teacher_gate_margin);

    CHECK(wubu_wizard_self_teacher_gate_position(&cfg, 1.5, 1.4),
          "teacher beating the student on the oracle byte is distilled");
    CHECK(!wubu_wizard_self_teacher_gate_position(&cfg, 1.4, 1.5),
          "teacher worse than the student is not distilled");
    CHECK(!wubu_wizard_self_teacher_gate_position(&cfg, 1.5, 1.5),
          "a tie is not distilled");

    cfg.teacher_gate_margin = 0.25;
    CHECK(!wubu_wizard_self_teacher_gate_position(&cfg, 1.5, 1.4),
          "an improvement inside the gate margin is skipped");
    CHECK(wubu_wizard_self_teacher_gate_position(&cfg, 1.5, 1.1),
          "an improvement beyond the gate margin is distilled");

    cfg.teacher_gate_margin = -0.1;
    CHECK(!wubu_wizard_self_teacher_gate_position(&cfg, 1.5, 1.4),
          "negative gate margin rejected");
    cfg.teacher_gate_margin = 0.0;
    CHECK(!wubu_wizard_self_teacher_gate_position(&cfg, NAN, 1.0),
          "non-finite student NLL rejected");
    CHECK(!wubu_wizard_self_teacher_gate_position(&cfg, 1.0, NAN),
          "non-finite teacher NLL rejected");
}

static void test_full_run(const char *tmpdir)
{
    printf("[6] short privileged self-teacher run\n");
    WuBuWizardSelfTeacherConfig cfg;
    wubu_wizard_self_teacher_default_cfg(&cfg);
    cfg.n_layers = 2u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.vocab_size = 256u;
    cfg.ctx_len = 16u;
    cfg.corpus_bytes = 4096u;
    cfg.eval_tokens = 1024u;
    cfg.ce_warmup_steps = 60u;
    cfg.lr_warmup_steps = 2u;
    cfg.distill_steps = 12u;
    cfg.batch_size = 4u;
    cfg.max_trajectory_tokens = 4u;
    cfg.min_outcome_tokens = 2u;
    cfg.feedback_tokens = 3u;
    cfg.seed = 4242u;
    /* Invariant coverage: record the measured BPC delta without claiming a win. */
    cfg.min_bpc_gain = -1000.0;

    char ckpt[512];
    snprintf(ckpt, sizeof(ckpt), "%s/self_teacher_student_%ld.wubu", tmpdir,
             (long)getpid());
    remove(ckpt);
    cfg.save_path = ckpt;

    WuBuWizardSelfTeacherReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_self_teacher_run(&cfg, &rep);

    printf("    measured: initial_bpc=%.6f baseline_bpc=%.6f student_bpc=%.6f "
           "bpc_gain=%.6f accepted=%zu truncated=%zu reasoning_only=%zu\n",
           rep.initial_bpc, rep.baseline_bpc, rep.student_bpc, rep.bpc_gain,
           rep.trajectories_accepted, rep.truncated_rejected,
           rep.reasoning_only_rejected);

    CHECK(rc == 0, "run returns 0 (status=%d)", rep.status);
    CHECK(rep.status == 0, "report status 0");
    CHECK(isfinite(rep.initial_bpc) && isfinite(rep.baseline_bpc) &&
          isfinite(rep.student_bpc) && isfinite(rep.bpc_gain),
          "BPC metrics finite");
    CHECK(isfinite(rep.mean_kl) && isfinite(rep.max_bn2),
          "KL / ball metrics finite");
    CHECK(isfinite(rep.student_oracle_nll) && isfinite(rep.teacher_oracle_nll) &&
          rep.oracle_nll_positions > 0u,
          "teacher/student oracle NLL diagnostics recorded "
          "(student=%.4f teacher=%.4f positions=%zu)",
          rep.student_oracle_nll, rep.teacher_oracle_nll,
          rep.oracle_nll_positions);
    CHECK(rep.teacher_gate_positions_kept +
              rep.teacher_gate_positions_skipped == rep.oracle_nll_positions,
          "teacher-gate kept+skipped == oracle positions (%zu + %zu == %zu)",
          rep.teacher_gate_positions_kept,
          rep.teacher_gate_positions_skipped, rep.oracle_nll_positions);
    CHECK(rep.feedback_leak_count == 0u, "zero feedback leaks (%llu)",
          (unsigned long long)rep.feedback_leak_count);
    CHECK(rep.feedback_isolated, "feedback_isolated flag set");
    CHECK(rep.student_view_digest != rep.teacher_view_digest,
          "student and teacher views are distinct");
    CHECK(rep.nan_inf_count == 0u, "zero NaN/Inf events");
    CHECK(rep.max_bn2 <= cfg.bn2_max, "max_bn2 %.4f <= %.4f",
          rep.max_bn2, cfg.bn2_max);

    CHECK(rep.trajectories_total ==
              cfg.distill_steps * (size_t)cfg.batch_size,
          "rollout accounting matches steps*batch (%zu)", rep.trajectories_total);
    CHECK(rep.trajectories_accepted + rep.truncated_rejected +
              rep.reasoning_only_rejected == rep.trajectories_total,
          "accepted + rejected == total");
    CHECK(rep.trajectories_accepted > 0u, "at least one trajectory accepted");
    CHECK(rep.truncated_rejected + rep.reasoning_only_rejected > 0u,
          "truncated/reasoning-only trajectories were rejected");
    CHECK(rep.steps_run == cfg.distill_steps, "all steps ran (%zu)",
          rep.steps_run);

    CHECK(rep.outcome_weight_mean >= rep.outcome_weight_min - 1e-12 &&
          rep.outcome_weight_mean <= rep.outcome_weight_max + 1e-12,
          "outcome weight mean inside min/max");
    if (rep.outcome_advantage_max > rep.outcome_advantage_min + 1e-12) {
        CHECK(rep.outcome_weight_max > rep.outcome_weight_min,
              "measured outcome advantage changes the distillation weight");
    }
    CHECK(access(ckpt, F_OK) == 0, "checkpoint written");
    remove(ckpt);
}

/* The privileged marker is a legal vocabulary symbol.  A run in which the
 * student samples that byte itself must not be reported as a
 * privileged-feedback leak and must not abort: the leak guard has to look at
 * the externally supplied student view, not at the model's own trajectory.
 * (Published geometry: the guard used to abort this exact run at step 10.) */
static void test_sampled_marker_is_not_a_leak(void)
{
    printf("[6] a self-sampled marker byte is not a feedback leak\n");
    WuBuWizardSelfTeacherConfig cfg;
    wubu_wizard_self_teacher_default_cfg(&cfg);
    cfg.n_layers = 2u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.vocab_size = 256u;
    cfg.ctx_len = 16u;
    cfg.corpus_bytes = 8192u;
    cfg.eval_tokens = 512u;
    cfg.ce_warmup_steps = 60u;
    cfg.lr_warmup_steps = 4u;
    cfg.distill_steps = 12u;
    cfg.batch_size = 8u;
    cfg.max_trajectory_tokens = 4u;
    cfg.min_outcome_tokens = 2u;
    cfg.feedback_tokens = 3u;
    cfg.warmup_lr = 0.003;
    cfg.lr_max = 0.00002;
    cfg.lr_min = 0.00002;
    cfg.temperature = 2.0;
    cfg.seed = 42u;
    /* Invariant coverage: record the measured BPC delta, no win claimed. */
    cfg.min_bpc_gain = -1000.0;

    WuBuWizardSelfTeacherReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_self_teacher_run(&cfg, &rep);
    printf("    measured: steps_run=%zu accepted=%zu truncated=%zu "
           "reasoning_only=%zu leak=%llu isolated=%d\n",
           rep.steps_run, rep.trajectories_accepted, rep.truncated_rejected,
           rep.reasoning_only_rejected,
           (unsigned long long)rep.feedback_leak_count,
           rep.feedback_isolated ? 1 : 0);
    CHECK(rc == 0, "self-teacher run returns 0 (status=%d)", rep.status);
    CHECK(rep.feedback_leak_count == 0u,
          "self-sampled marker byte is not counted as a leak (%llu)",
          (unsigned long long)rep.feedback_leak_count);
    CHECK(rep.feedback_isolated, "feedback_isolated remains true");
    CHECK(rep.steps_run == cfg.distill_steps,
          "all self-teacher steps ran (%zu/%zu)", rep.steps_run,
          cfg.distill_steps);
    CHECK(rep.trajectories_accepted > 0u, "trajectories accepted");
}

/* A prompt that really carries the privileged marker is a leak: the run must
 * fail closed, report the leak and stop before the step budget is spent. */
static void test_tainted_prompt_aborts(const char *tmpdir)
{
    printf("[7] a prompt carrying the privileged marker aborts as a leak\n");
    char tainted_path[512];
    snprintf(tainted_path, sizeof(tainted_path), "%s/tainted_train_%ld.bin",
             tmpdir, (long)getpid());
    size_t tainted_len = 8192u;
    uint8_t *tainted = (uint8_t *)malloc(tainted_len);
    CHECK(tainted != NULL, "tainted corpus alloc");
    if (!tainted) return;
    for (size_t i = 0u; i < tainted_len; i++) {
        tainted[i] = (i % 2u) ? 0x1Fu : (uint8_t)'a';
    }
    FILE *fp = fopen(tainted_path, "wb");
    CHECK(fp != NULL, "tainted corpus open");
    if (!fp) { free(tainted); return; }
    CHECK(fwrite(tainted, 1u, tainted_len, fp) == tainted_len,
          "tainted corpus write");
    fclose(fp);
    free(tainted);

    WuBuWizardSelfTeacherConfig cfg;
    wubu_wizard_self_teacher_default_cfg(&cfg);
    cfg.n_layers = 2u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.vocab_size = 256u;
    cfg.ctx_len = 16u;
    cfg.eval_tokens = 512u;
    cfg.ce_warmup_steps = 0u;
    cfg.lr_warmup_steps = 1u;
    cfg.distill_steps = 8u;
    cfg.batch_size = 8u;
    cfg.max_trajectory_tokens = 4u;
    cfg.min_outcome_tokens = 2u;
    cfg.feedback_tokens = 3u;
    cfg.lr_max = 0.001;
    cfg.lr_min = 0.001;
    cfg.temperature = 2.0;
    cfg.seed = 5u;
    cfg.train_path = tainted_path;
    cfg.min_bpc_gain = -1000.0;

    WuBuWizardSelfTeacherReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_self_teacher_run(&cfg, &rep);
    printf("    measured: steps_run=%zu accepted=%zu leak=%llu isolated=%d\n",
           rep.steps_run, rep.trajectories_accepted,
           (unsigned long long)rep.feedback_leak_count,
           rep.feedback_isolated ? 1 : 0);
    CHECK(rc != 0, "tainted run fails closed (rc=%d)", rc);
    CHECK(rep.feedback_leak_count > 0u,
          "marker in the student view is counted as a leak (%llu)",
          (unsigned long long)rep.feedback_leak_count);
    CHECK(!rep.feedback_isolated, "feedback_isolated is false");
    CHECK(rep.steps_run < cfg.distill_steps,
          "leak aborts before the step budget (%zu/%zu)", rep.steps_run,
          cfg.distill_steps);
    remove(tainted_path);
}

int main(void)
{
    char tmpdir[256];
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/wubu_self_teacher_test_%ld",
             (long)getpid());
    char mk[512];
    snprintf(mk, sizeof(mk), "mkdir -p %s", tmpdir);
    if (system(mk) != 0) {
        fprintf(stderr, "cannot create temp dir %s\n", tmpdir);
        return 1;
    }

    test_defaults();
    test_view_isolation();
    test_trajectory_rejection();
    test_outcome_weight();
    test_teacher_gate();
    test_full_run(tmpdir);
    test_sampled_marker_is_not_a_leak();
    test_tainted_prompt_aborts(tmpdir);

    char rm[600];
    snprintf(rm, sizeof(rm), "rm -rf %s", tmpdir);
    (void)system(rm);

    printf("test_wizard_self_teacher: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

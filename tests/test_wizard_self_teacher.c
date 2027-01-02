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
 */
#include "wubu_wizard_distill.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static bool g_seed7_measured = false;
static WuBuWizardSelfTeacherReport g_seed7_rep;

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
    CHECK(cfg.consensus_samples >= 2u, "default consensus_samples=%u",
          cfg.consensus_samples);
    CHECK(cfg.consensus_threshold > 0.0 && cfg.consensus_threshold <= 1.0,
          "default consensus_threshold in (0,1] (%.3f)",
          cfg.consensus_threshold);
    CHECK(cfg.teacher_gate_compatibility == 0u &&
              cfg.distill_empty_step_noop == 0u &&
              cfg.teacher_target_oracle == 0u,
          "new gates default off to preserve the Lane 16 default path");
    CHECK(isfinite(cfg.oracle_target_gap) && cfg.oracle_target_gap > 0.0,
          "default oracle_target_gap > 0 (%.3f)", cfg.oracle_target_gap);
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

static void self_teacher_small_cfg(WuBuWizardSelfTeacherConfig *cfg)
{
    wubu_wizard_self_teacher_default_cfg(cfg);
    cfg->n_layers = 2u;
    cfg->d_model = 32u;
    cfg->n_heads = 4u;
    cfg->d_ff = 64u;
    cfg->vocab_size = 256u;
    cfg->ctx_len = 16u;
    cfg->corpus_bytes = 4096u;
    cfg->eval_tokens = 1024u;
    cfg->ce_warmup_steps = 60u;
    cfg->lr_warmup_steps = 2u;
    cfg->distill_steps = 12u;
    cfg->batch_size = 4u;
    cfg->max_trajectory_tokens = 4u;
    cfg->min_outcome_tokens = 2u;
    cfg->feedback_tokens = 3u;
    cfg->seed = 4242u;
    cfg->min_bpc_gain = -1000.0;
}

static int write_pattern_file(const char *path, const char *pattern,
                              size_t total)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t plen = strlen(pattern);
    size_t written = 0u;
    while (written < total) {
        size_t chunk = total - written < plen ? total - written : plen;
        if (fwrite(pattern, 1u, chunk, fp) != chunk) {
            fclose(fp);
            return -1;
        }
        written += chunk;
    }
    fclose(fp);
    return 0;
}

static char *read_whole_file(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';
    return buf;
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

static void test_consensus_gate(void)
{
    printf("[10] consensus gate accepts only k-rollout agreement\n");
    WuBuWizardSelfTeacherConfig cfg;
    wubu_wizard_self_teacher_default_cfg(&cfg);
    cfg.consensus_samples = 3u;
    cfg.consensus_threshold = 0.5;

    const uint8_t a[3] = { 'a', 'b', ' ' };
    const uint8_t b[3] = { 'x', 'y', ' ' };
    const uint8_t c[3] = { 'q', 'r', ' ' };
    const uint8_t *ans_pass[3] = { a, a, b };
    const size_t len_pass[3] = { 2u, 2u, 2u };
    const uint8_t *ans_split[3] = { a, b, c };
    const size_t len_split[3] = { 2u, 2u, 2u };
    const uint8_t *ans_three[3] = { a, a, a };
    const uint8_t *ans_bad[3] = { a, a, NULL };
    const size_t len_bad[3] = { 2u, 2u, 2u };
    const uint8_t *ans_abstain[3] = { a, b, NULL };
    const size_t len_abstain[3] = { 2u, 2u, 0u };

    size_t modal = 0u;
    CHECK(wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_pass, len_pass, 3u, &modal) && modal == 2u,
          "2/3 agreeing answers pass consensus (modal=%zu)", modal);
    CHECK(wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_three, len_pass, 3u, &modal) && modal == 3u,
          "3/3 agreeing answers pass consensus (modal=%zu)", modal);
    modal = 99u;
    CHECK(!wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_split, len_split, 3u, &modal) && modal == 1u,
          "no modal group fails consensus (modal=%zu)", modal);
    CHECK(!wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_abstain, len_abstain, 3u, &modal) && modal == 1u,
          "abstaining rollouts do not create consensus (modal=%zu)", modal);
    CHECK(!wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_bad, len_bad, 3u, &modal),
          "explicit NULL answer rejected");

    cfg.consensus_threshold = 0.67;
    CHECK(!wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_pass, len_pass, 3u, &modal),
          "2/3 below a 0.67 threshold is rejected");
    CHECK(wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_three, len_pass, 3u, &modal),
          "3/3 passes a 0.67 threshold");

    cfg.consensus_samples = 2u;
    cfg.consensus_threshold = 0.5;
    const uint8_t *ans_two[2] = { a, a };
    const size_t len_two[2] = { 2u, 2u };
    CHECK(wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_two, len_two, 2u, &modal) && modal == 2u,
          "2/2 agreeing answers pass consensus");
    const uint8_t *ans_one[2] = { a, b };
    CHECK(!wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_one, len_two, 2u, &modal),
          "1/2 does not satisfy consensus (needs at least two)");

    cfg.consensus_samples = 0u;
    CHECK(wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_split, len_split, 3u, &modal),
          "consensus_samples < 2 disables the gate");

    cfg.consensus_samples = 3u;
    cfg.consensus_threshold = NAN;
    CHECK(!wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_pass, len_pass, 3u, &modal),
          "non-finite threshold fails closed");
    cfg.consensus_threshold = 1.5;
    CHECK(!wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_pass, len_pass, 3u, &modal),
          "threshold above 1 fails closed");
    cfg.consensus_threshold = 0.5;
    CHECK(!wubu_wizard_self_teacher_consensus_gate(
              &cfg, ans_pass, len_pass, 2u, &modal),
          "answer count must match consensus_samples");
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
    /* This case exercises the pre-consensus path; the consensus-gated path
     * has its own coverage in test_consensus_full_run. */
    cfg.consensus_samples = 0u;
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
    CHECK(rep.drift_control_ran, "matched zero-kept control was measured");
    CHECK(isfinite(rep.control_bpc) && isfinite(rep.drift_gain) &&
          isfinite(rep.distill_gain),
          "control_bpc / drift_gain / distill_gain finite");
    CHECK(fabs((rep.drift_gain + rep.distill_gain) - rep.bpc_gain) < 1e-9,
          "bpc_gain splits into drift + distillation "
          "(%.9f + %.9f == %.9f)",
          rep.drift_gain, rep.distill_gain, rep.bpc_gain);
    CHECK(fabs((rep.baseline_bpc - rep.control_bpc) - rep.drift_gain) < 1e-9 &&
          fabs((rep.control_bpc - rep.student_bpc) - rep.distill_gain) < 1e-9,
          "drift/distillation gains follow their control definitions");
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
    /* This test covers feedback-marker isolation, not the consensus gate. */
    cfg.consensus_samples = 0u;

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

static void test_consensus_full_run(const char *tmpdir)
{
    (void)tmpdir;
    printf("[11] consensus-gated run accounts for passed/rejected questions\n");
    WuBuWizardSelfTeacherConfig cfg;
    self_teacher_small_cfg(&cfg);
    cfg.consensus_samples = 3u;
    cfg.consensus_threshold = 0.5;
    cfg.min_bpc_gain = -1000.0;

    WuBuWizardSelfTeacherReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_self_teacher_run(&cfg, &rep);
    printf("    consensus: rc=%d questions=%zu passed=%zu rejected=%zu "
           "positions_passed=%zu positions_rejected=%zu kept=%zu\n",
           rc, rep.consensus_questions_total, rep.consensus_questions_passed,
           rep.consensus_questions_rejected, rep.consensus_positions_passed,
           rep.consensus_positions_rejected, rep.teacher_gate_positions_kept);

    CHECK(rep.consensus_questions_total == rep.trajectories_accepted,
          "every accepted trajectory is consensus-evaluated (%zu == %zu)",
          rep.consensus_questions_total, rep.trajectories_accepted);
    CHECK(rep.consensus_questions_passed + rep.consensus_questions_rejected ==
              rep.consensus_questions_total,
          "passed + rejected == consensus_questions_total");
    CHECK(rep.consensus_positions_passed + rep.consensus_positions_rejected ==
              rep.oracle_nll_positions,
          "consensus position accounting matches oracle positions (%zu + %zu == %zu)",
          rep.consensus_positions_passed, rep.consensus_positions_rejected,
          rep.oracle_nll_positions);
    CHECK(rep.teacher_gate_positions_kept <= rep.consensus_positions_passed,
          "positions kept are a subset of consensus-passed positions");
    CHECK(rep.teacher_gate_positions_kept +
              rep.teacher_gate_positions_skipped == rep.oracle_nll_positions,
          "kept + skipped still matches oracle positions");
    if (rep.consensus_questions_passed == 0u) {
        CHECK(rep.teacher_gate_positions_kept == 0u,
              "no consensus means zero kept positions");
        CHECK(rc != 0, "a consensus-gated run with zero kept positions fails closed");
    }
}

static void test_gate_fail_closed(const char *tmpdir)
{
    (void)tmpdir;
    printf("[7] unreachable gate margin fails closed (zero kept, zero KL)\n");
    WuBuWizardSelfTeacherConfig cfg;
    self_teacher_small_cfg(&cfg);
    cfg.teacher_gate_margin = 1.0e9;

    WuBuWizardSelfTeacherReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_self_teacher_run(&cfg, &rep);

    printf("    zero-kept control: baseline_bpc=%.6f student_bpc=%.6f "
           "bpc_gain=%.6f kept=%zu skipped=%zu mean_kl=%.6g\n",
           rep.baseline_bpc, rep.student_bpc, rep.bpc_gain,
           rep.teacher_gate_positions_kept,
           rep.teacher_gate_positions_skipped, rep.mean_kl);

    CHECK(rc != 0 && rep.status != 0,
          "run fails when the gate keeps zero positions (rc=%d status=%d)",
          rc, rep.status);
    CHECK(rep.teacher_gate_positions_kept == 0u,
          "unreachable margin keeps zero positions (%zu)",
          rep.teacher_gate_positions_kept);
    CHECK(rep.oracle_nll_positions > 0u &&
              rep.teacher_gate_positions_skipped == rep.oracle_nll_positions,
          "all oracle positions skipped (%zu == %zu)",
          rep.teacher_gate_positions_skipped, rep.oracle_nll_positions);
    CHECK(fabs(rep.mean_kl) < 1e-9,
          "skipped positions contribute zero KL (mean_kl=%.6g)", rep.mean_kl);
    CHECK(isfinite(rep.bpc_gain),
          "zero-kept control still reports a finite BPC gain (%.6f)",
          rep.bpc_gain);
    CHECK(rep.drift_control_ran && rep.control_bpc == rep.student_bpc &&
          rep.distill_gain == 0.0 && rep.drift_gain == rep.bpc_gain,
          "a zero-kept run attributes the whole delta to drift "
          "(drift=%.6f distill=%.6f)", rep.drift_gain, rep.distill_gain);
}

static void test_gate_val_independent(const char *tmpdir)
{
    printf("[8] gate decisions never read the held-out validation corpus\n");
    char val_a[512];
    char val_b[512];
    snprintf(val_a, sizeof(val_a), "%s/val_a.bin", tmpdir);
    snprintf(val_b, sizeof(val_b), "%s/val_b.bin", tmpdir);
    const char *text_a = "wubu ball curve tangent loop plato key distill ";
    const char *text_b = "manifold geodesic token batch seed student teacher shard ";
    CHECK(write_pattern_file(val_a, text_a, 4096u) == 0, "wrote val_a.bin");
    CHECK(write_pattern_file(val_b, text_b, 4096u) == 0, "wrote val_b.bin");

    WuBuWizardSelfTeacherConfig cfg;
    self_teacher_small_cfg(&cfg);
    /* Gate independence from the held-out corpus does not depend on the
     * consensus mechanism, so exercise the L22 path deterministically. */
    cfg.consensus_samples = 0u;
    cfg.min_bpc_gain = -1000.0;

    WuBuWizardSelfTeacherReport ra;
    WuBuWizardSelfTeacherReport rb;
    memset(&ra, 0, sizeof(ra));
    memset(&rb, 0, sizeof(rb));
    cfg.val_path = val_a;
    int rc_a = wubu_wizard_self_teacher_run(&cfg, &ra);
    cfg.val_path = val_b;
    int rc_b = wubu_wizard_self_teacher_run(&cfg, &rb);

    CHECK(rc_a == 0 && rc_b == 0, "both validation corpora complete (rc=%d/%d)",
          rc_a, rc_b);
    CHECK(ra.teacher_gate_positions_kept == rb.teacher_gate_positions_kept &&
              ra.teacher_gate_positions_skipped == rb.teacher_gate_positions_skipped,
          "gate counts independent of held-out corpus (kept %zu/%zu skipped %zu/%zu)",
          ra.teacher_gate_positions_kept, rb.teacher_gate_positions_kept,
          ra.teacher_gate_positions_skipped, rb.teacher_gate_positions_skipped);
    CHECK(ra.oracle_nll_positions == rb.oracle_nll_positions &&
              ra.student_oracle_nll == rb.student_oracle_nll &&
              ra.teacher_oracle_nll == rb.teacher_oracle_nll,
          "oracle NLL diagnostics independent of held-out corpus");
    CHECK(fabs(ra.baseline_bpc - rb.baseline_bpc) > 1e-9,
          "the held-out corpora actually differ (%.6f vs %.6f)",
          ra.baseline_bpc, rb.baseline_bpc);
    CHECK(ra.feedback_leak_count == 0u && rb.feedback_leak_count == 0u,
          "zero feedback leaks on both corpora");
    remove(val_a);
    remove(val_b);
}

static void test_teacher_adapt_disabled(void)
{
    printf("[12] privileged teacher adaptation disabled is a no-op\n");
    WuBuWizardSelfTeacherConfig cfg;
    self_teacher_small_cfg(&cfg);
    CHECK(cfg.teacher_adapt_steps == 0u,
          "default teacher_adapt_steps is opt-in (%u)", cfg.teacher_adapt_steps);
    CHECK(cfg.teacher_adapt_lr > 0.0 && isfinite(cfg.teacher_adapt_lr),
          "default teacher_adapt_lr valid (%.4g)", cfg.teacher_adapt_lr);
    CHECK(cfg.teacher_adapt_kl_weight >= 0.0 &&
          isfinite(cfg.teacher_adapt_kl_weight),
          "default teacher_adapt_kl_weight valid (%.4g)",
          cfg.teacher_adapt_kl_weight);

    WuBuWizardDistillConfig dcfg;
    wubu_wizard_distill_default_cfg(&dcfg);
    dcfg.n_layers = cfg.n_layers;
    dcfg.d_model = cfg.d_model;
    dcfg.n_heads = cfg.n_heads;
    dcfg.d_ff = cfg.d_ff;
    dcfg.vocab_size = cfg.vocab_size;
    dcfg.ctx_len = cfg.ctx_len;
    WuBuConfig mcfg;
    CHECK(wubu_wizard_distill_config_to_model(&dcfg, &mcfg) == 0,
          "small model config builds");
    WuBuModel student;
    WuBuModel teacher;
    memset(&student, 0, sizeof(student));
    memset(&teacher, 0, sizeof(teacher));
    CHECK(wubu_init(&student, &mcfg, cfg.seed) == 0, "student init");
    CHECK(wubu_init(&teacher, &mcfg, cfg.seed) == 0, "teacher init");
    memcpy(teacher.params, student.params, student.n_params * sizeof(float));

    float *snap = (float *)malloc(student.n_params * sizeof(float));
    CHECK(snap != NULL, "snapshot allocated");
    if (snap) {
        memcpy(snap, teacher.params, student.n_params * sizeof(float));
        uint8_t *corpus = (uint8_t *)malloc(4096u);
        CHECK(corpus != NULL, "corpus allocated");
        if (corpus) {
            for (size_t i = 0u; i < 4096u; i++) {
                corpus[i] = (uint8_t)('a' + (i * 7u) % 26u);
            }
            WuBuWizardTeacherAdaptReport rep;
            uint64_t rng = 123456789u;
            int rc = wubu_wizard_teacher_adapt(&cfg, &teacher, &student,
                                               corpus, 4096u, 8u, 4u, 4u,
                                               &rng, &rep);
            CHECK(rc == 0, "disabled adaptation returns 0 (rc=%d)", rc);
            CHECK(rep.attempted_updates == 0u && rep.accepted_updates == 0u &&
                  rep.rejected_updates == 0u,
                  "disabled adaptation attempts no updates");
            CHECK(!rep.accepted, "disabled adaptation reports not accepted");
            CHECK(memcmp(teacher.params, snap,
                         student.n_params * sizeof(float)) == 0,
                  "disabled adaptation leaves the teacher untouched");
            CHECK(rng == 123456789u,
                  "disabled adaptation consumes no RNG state");
            free(corpus);
        }
        free(snap);
    }
    wubu_free(&student);
    wubu_free(&teacher);
}

static void test_teacher_adapt_accept_and_isolation(void)
{
    printf("[13] privileged teacher adaptation lowers NLL, keeps student frozen, is deterministic\n");
    WuBuWizardSelfTeacherConfig cfg;
    self_teacher_small_cfg(&cfg);
    cfg.teacher_adapt_steps = 2u;
    cfg.teacher_adapt_lr = 3.0e-4;
    cfg.teacher_adapt_kl_weight = 1.0;

    WuBuWizardDistillConfig dcfg;
    wubu_wizard_distill_default_cfg(&dcfg);
    dcfg.n_layers = cfg.n_layers;
    dcfg.d_model = cfg.d_model;
    dcfg.n_heads = cfg.n_heads;
    dcfg.d_ff = cfg.d_ff;
    dcfg.vocab_size = cfg.vocab_size;
    dcfg.ctx_len = cfg.ctx_len;
    WuBuConfig mcfg;
    CHECK(wubu_wizard_distill_config_to_model(&dcfg, &mcfg) == 0,
          "small model config builds");

    WuBuModel student;
    WuBuModel teacher;
    memset(&student, 0, sizeof(student));
    memset(&teacher, 0, sizeof(teacher));
    CHECK(wubu_init(&student, &mcfg, cfg.seed) == 0, "student init");
    CHECK(wubu_init(&teacher, &mcfg, cfg.seed) == 0, "teacher init");
    memcpy(teacher.params, student.params, student.n_params * sizeof(float));

    const size_t n = student.n_params;
    float *student_snap = (float *)malloc(n * sizeof(float));
    float *teacher_snap = (float *)malloc(n * sizeof(float));
    float *teacher_run2 = (float *)malloc(n * sizeof(float));
    uint8_t *corpus = (uint8_t *)malloc(4096u);
    CHECK(student_snap && teacher_snap && teacher_run2 && corpus,
          "test buffers allocated");
    if (student_snap && teacher_snap && teacher_run2 && corpus) {
        memcpy(student_snap, student.params, n * sizeof(float));
        memcpy(teacher_snap, teacher.params, n * sizeof(float));
        for (size_t i = 0u; i < 4096u; i++) {
            corpus[i] = (uint8_t)('a' + (i * 7u) % 26u);
        }

        WuBuWizardTeacherAdaptReport rep;
        uint64_t rng = 424242u;
        int rc = wubu_wizard_teacher_adapt(&cfg, &teacher, &student,
                                           corpus, 4096u, 8u, 4u, 4u,
                                           &rng, &rep);
        CHECK(rc == 0, "adaptation returns 0 (rc=%d)", rc);
        CHECK(rep.attempted_updates == cfg.teacher_adapt_steps,
              "attempted updates = teacher_adapt_steps (%zu)",
              rep.attempted_updates);
        CHECK(rep.accepted_updates + rep.rejected_updates ==
                  rep.attempted_updates,
              "accepted + rejected == attempted");
        CHECK(rep.accepted, "adaptation accepted (nll %.6f -> %.6f)",
              rep.nll_before, rep.nll_after);
        CHECK(isfinite(rep.nll_before) && isfinite(rep.nll_after) &&
                  rep.nll_after < rep.nll_before,
              "privileged oracle NLL strictly improved");
        CHECK(memcmp(student.params, student_snap, n * sizeof(float)) == 0,
              "frozen student snapshot was never modified");
        CHECK(memcmp(teacher.params, teacher_snap, n * sizeof(float)) != 0,
              "adapted teacher params changed");
        CHECK(rng != 424242u, "adaptation consumed its own RNG stream");

        memcpy(teacher_run2, teacher.params, n * sizeof(float));
        memcpy(teacher.params, teacher_snap, n * sizeof(float));
        WuBuWizardTeacherAdaptReport rep2;
        uint64_t rng2 = 424242u;
        rc = wubu_wizard_teacher_adapt(&cfg, &teacher, &student,
                                       corpus, 4096u, 8u, 4u, 4u,
                                       &rng2, &rep2);
        CHECK(rc == 0 && rep2.accepted == rep.accepted &&
                  rep2.nll_before == rep.nll_before &&
                  rep2.nll_after == rep.nll_after,
              "same RNG stream reproduces the same acceptance and NLLs");
        CHECK(memcmp(teacher.params, teacher_run2, n * sizeof(float)) == 0,
              "same RNG stream reproduces the adapted teacher exactly");
    }
    free(student_snap);
    free(teacher_snap);
    free(teacher_run2);
    free(corpus);
    wubu_free(&student);
    wubu_free(&teacher);
}

static void test_teacher_adapt_rollback(void)
{
    printf("[14] teacher adaptation rolls back on bound violation / no improvement\n");
    WuBuWizardSelfTeacherConfig cfg;
    self_teacher_small_cfg(&cfg);
    cfg.teacher_adapt_steps = 2u;
    cfg.teacher_adapt_kl_weight = 1.0;

    WuBuWizardDistillConfig dcfg;
    wubu_wizard_distill_default_cfg(&dcfg);
    dcfg.n_layers = cfg.n_layers;
    dcfg.d_model = cfg.d_model;
    dcfg.n_heads = cfg.n_heads;
    dcfg.d_ff = cfg.d_ff;
    dcfg.vocab_size = cfg.vocab_size;
    dcfg.ctx_len = cfg.ctx_len;
    WuBuConfig mcfg;
    CHECK(wubu_wizard_distill_config_to_model(&dcfg, &mcfg) == 0,
          "small model config builds");

    WuBuModel student;
    WuBuModel teacher;
    memset(&student, 0, sizeof(student));
    memset(&teacher, 0, sizeof(teacher));
    CHECK(wubu_init(&student, &mcfg, cfg.seed) == 0, "student init");
    CHECK(wubu_init(&teacher, &mcfg, cfg.seed) == 0, "teacher init");
    memcpy(teacher.params, student.params, student.n_params * sizeof(float));
    const size_t n = student.n_params;
    float *snap = (float *)malloc(n * sizeof(float));
    uint8_t *corpus = (uint8_t *)malloc(4096u);
    CHECK(snap && corpus, "rollback buffers allocated");
    if (snap && corpus) {
        memcpy(snap, teacher.params, n * sizeof(float));
        for (size_t i = 0u; i < 4096u; i++) {
            corpus[i] = (uint8_t)('a' + (i * 5u) % 26u);
        }

        /* Ball-guard violation: a huge step pushes the embedding off the ball
         * and the optimizer reverts it; the whole adaptation must be rejected. */
        cfg.teacher_adapt_lr = 1.0e3;
        WuBuWizardTeacherAdaptReport rep;
        uint64_t rng = 7u;
        int rc = wubu_wizard_teacher_adapt(&cfg, &teacher, &student,
                                           corpus, 4096u, 8u, 4u, 4u,
                                           &rng, &rep);
        CHECK(rc == 0, "bound-violating adaptation still returns 0");
        CHECK(!rep.accepted, "bound-violating adaptation is rejected");
        CHECK(rep.accepted_updates == 0u &&
              rep.rejected_updates == rep.attempted_updates &&
              rep.attempted_updates >= 1u &&
              rep.attempted_updates <= cfg.teacher_adapt_steps,
              "all attempted updates counted as rejected (%zu of %u)",
              rep.attempted_updates, cfg.teacher_adapt_steps);
        CHECK(memcmp(teacher.params, snap, n * sizeof(float)) == 0,
              "teacher snapshot restored bit-for-bit after bound violation");
        CHECK(rep.nll_after == rep.nll_before,
              "rejected adaptation reports the restored NLL");

        /* No-improvement path: a step too small to change any float32 param
         * cannot lower the NLL, so the snapshot is restored. */
        memset(&rep, 0, sizeof(rep));
        cfg.teacher_adapt_lr = 1.0e-30;
        cfg.teacher_adapt_steps = 1u;
        rng = 7u;
        rc = wubu_wizard_teacher_adapt(&cfg, &teacher, &student,
                                       corpus, 4096u, 8u, 4u, 4u,
                                       &rng, &rep);
        CHECK(rc == 0, "no-improvement adaptation returns 0");
        CHECK(!rep.accepted, "non-improving adaptation is rejected");
        CHECK(rep.nll_after == rep.nll_before,
              "non-improving adaptation leaves nll_after == nll_before");
        CHECK(memcmp(teacher.params, snap, n * sizeof(float)) == 0,
              "teacher snapshot restored bit-for-bit after no improvement");
    }
    free(snap);
    free(corpus);
    wubu_free(&student);
    wubu_free(&teacher);
}

static void test_teacher_adapt_invalid_config(void)
{
    printf("[15] teacher adaptation rejects invalid configuration\n");
    WuBuWizardSelfTeacherConfig cfg;
    self_teacher_small_cfg(&cfg);
    cfg.min_bpc_gain = -1000.0;

    WuBuWizardSelfTeacherReport rep;
    memset(&rep, 0, sizeof(rep));
    cfg.teacher_adapt_steps = 1u;
    cfg.teacher_adapt_lr = 0.0;
    CHECK(wubu_wizard_self_teacher_run(&cfg, &rep) != 0,
          "zero teacher_adapt_lr rejected");

    cfg.teacher_adapt_lr = -1.0e-4;
    CHECK(wubu_wizard_self_teacher_run(&cfg, &rep) != 0,
          "negative teacher_adapt_lr rejected");

    cfg.teacher_adapt_lr = NAN;
    CHECK(wubu_wizard_self_teacher_run(&cfg, &rep) != 0,
          "NaN teacher_adapt_lr rejected");

    cfg.teacher_adapt_lr = 1.0e-4;
    cfg.teacher_adapt_kl_weight = -0.1;
    CHECK(wubu_wizard_self_teacher_run(&cfg, &rep) != 0,
          "negative teacher_adapt_kl_weight rejected");

    cfg.teacher_adapt_kl_weight = NAN;
    CHECK(wubu_wizard_self_teacher_run(&cfg, &rep) != 0,
          "NaN teacher_adapt_kl_weight rejected");

    cfg.teacher_adapt_kl_weight = 1.0;
    cfg.feedback_tokens = cfg.max_trajectory_tokens + 1u;
    CHECK(wubu_wizard_self_teacher_run(&cfg, &rep) != 0,
          "feedback longer than the oracle window rejected");

    /* The routine itself also rejects invalid learning-rate/weight values. */
    cfg.feedback_tokens = 3u;
    cfg.teacher_adapt_lr = 0.0;
    WuBuWizardDistillConfig dcfg;
    wubu_wizard_distill_default_cfg(&dcfg);
    dcfg.n_layers = cfg.n_layers;
    dcfg.d_model = cfg.d_model;
    dcfg.n_heads = cfg.n_heads;
    dcfg.d_ff = cfg.d_ff;
    dcfg.vocab_size = cfg.vocab_size;
    dcfg.ctx_len = cfg.ctx_len;
    WuBuConfig mcfg;
    int rc = wubu_wizard_distill_config_to_model(&dcfg, &mcfg);
    if (rc == 0) {
        WuBuModel student;
        WuBuModel teacher;
        memset(&student, 0, sizeof(student));
        memset(&teacher, 0, sizeof(teacher));
        if (wubu_init(&student, &mcfg, cfg.seed) == 0 &&
            wubu_init(&teacher, &mcfg, cfg.seed) == 0) {
            uint8_t corpus[512];
            memset(corpus, 'q', sizeof(corpus));
            WuBuWizardTeacherAdaptReport arep;
            uint64_t rng = 1u;
            CHECK(wubu_wizard_teacher_adapt(&cfg, &teacher, &student,
                                            corpus, sizeof(corpus), 8u, 4u,
                                            2u, &rng, &arep) != 0,
                  "routine rejects invalid teacher_adapt_lr");
        }
        wubu_free(&student);
        wubu_free(&teacher);
    }
}

static void test_teacher_adapt_full_run(void)
{
    printf("[16] adapted full run is deterministic and leak-free\n");
    WuBuWizardSelfTeacherConfig base;
    self_teacher_small_cfg(&base);
    base.consensus_samples = 0u;
    base.min_bpc_gain = -1000.0;

    WuBuWizardSelfTeacherReport no_adapt;
    memset(&no_adapt, 0, sizeof(no_adapt));
    int rc_no = wubu_wizard_self_teacher_run(&base, &no_adapt);
    CHECK(rc_no == 0, "baseline run completes (rc=%d)", rc_no);
    CHECK(!no_adapt.teacher_adapt_ran &&
          no_adapt.teacher_adapt_updates_attempted == 0u,
          "teacher_adapt_steps=0 reports no adaptation");

    WuBuWizardSelfTeacherConfig cfg = base;
    cfg.teacher_adapt_steps = 1u;
    cfg.teacher_adapt_lr = 3.0e-4;
    cfg.teacher_adapt_kl_weight = 1.0;

    WuBuWizardSelfTeacherReport a;
    WuBuWizardSelfTeacherReport b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    int rc_a = wubu_wizard_self_teacher_run(&cfg, &a);
    int rc_b = wubu_wizard_self_teacher_run(&cfg, &b);
    printf("    adapted: rc=%d bpc_gain=%.6f adapt calls=%zu accepted=%zu "
           "attempted=%zu nll %.6f -> %.6f\n",
           rc_a, a.bpc_gain, a.teacher_adapt_calls,
           a.teacher_adapt_calls_accepted,
           a.teacher_adapt_updates_attempted,
           a.teacher_adapt_nll_before, a.teacher_adapt_nll_after);

    CHECK(rc_a == 0 && rc_b == 0, "both adapted runs complete (%d/%d)",
          rc_a, rc_b);
    CHECK(a.teacher_adapt_ran && a.teacher_adapt_calls == cfg.distill_steps,
          "adaptation ran on every self-teacher step (%zu)",
          a.teacher_adapt_calls);
    CHECK(a.teacher_adapt_updates_attempted ==
              cfg.distill_steps * (size_t)cfg.teacher_adapt_steps,
          "attempted updates match steps*teacher_adapt_steps");
    CHECK(a.teacher_adapt_updates_accepted +
              a.teacher_adapt_updates_rejected ==
              a.teacher_adapt_updates_attempted,
          "accepted + rejected == attempted");
    CHECK(isfinite(a.teacher_adapt_nll_before) &&
          isfinite(a.teacher_adapt_nll_after),
          "adaptation NLL diagnostics finite");
    CHECK(a.feedback_leak_count == 0u && a.feedback_isolated,
          "zero feedback leaks with adaptation enabled");
    CHECK(a.student_view_digest == no_adapt.student_view_digest &&
              a.teacher_view_digest == no_adapt.teacher_view_digest,
          "adaptation does not perturb the student rollout stream "
          "(digests match the no-adaptation run)");
    CHECK(a.bpc_gain == b.bpc_gain && a.student_bpc == b.student_bpc &&
              a.teacher_adapt_nll_before == b.teacher_adapt_nll_before &&
              a.teacher_adapt_nll_after == b.teacher_adapt_nll_after &&
              a.teacher_adapt_calls_accepted == b.teacher_adapt_calls_accepted,
          "adapted full run is bit-for-bit deterministic");
}

static void test_target_compatible(void)
{
    printf("[17] teacher target compatibility requires KL step to reduce oracle CE\n");
    float student[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float good[4] = {0.0f, 1.7f, 0.0f, 0.0f};
    float bad[4] = {0.6f, -0.9f, 0.0f, 0.0f};
    float nanv[4] = {0.0f, NAN, 0.0f, 0.0f};
    CHECK(wubu_wizard_self_teacher_target_compatible(student, good, 4u, 1u, 1.0),
          "teacher mass on the oracle byte is compatible");
    CHECK(!wubu_wizard_self_teacher_target_compatible(student, bad, 4u, 1u, 1.0),
          "teacher mass away from the oracle byte is rejected");
    CHECK(!wubu_wizard_self_teacher_target_compatible(student, nanv, 4u, 1u, 1.0),
          "non-finite teacher logits fail closed");
    CHECK(!wubu_wizard_self_teacher_target_compatible(student, good, 4u, 1u, 0.0),
          "zero temperature fails closed");
    CHECK(!wubu_wizard_self_teacher_target_compatible(NULL, good, 4u, 1u, 1.0),
          "NULL student logits fail closed");
    CHECK(!wubu_wizard_self_teacher_target_compatible(student, good, 4u, 9u, 1.0),
          "out-of-vocabulary oracle byte fails closed");
}

static void test_empty_step_noop(char *tmpdir)
{
    printf("[18] empty-step no-op makes the zero-kept control a true no-op\n");
    WuBuWizardSelfTeacherConfig cfg;
    self_teacher_small_cfg(&cfg);
    cfg.teacher_gate_margin = 1.0e9;
    cfg.distill_empty_step_noop = 1u;
    cfg.min_bpc_gain = -1000.0;
    cfg.save_path = NULL;
    (void)tmpdir;

    WuBuWizardSelfTeacherReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_self_teacher_run(&cfg, &rep);
    printf("    noop: rc=%d baseline=%.6f student=%.6f bpc_gain=%.6g "
           "drift=%.6g distill=%.6g skipped=%zu\n",
           rc, rep.baseline_bpc, rep.student_bpc, rep.bpc_gain,
           rep.drift_gain, rep.distill_gain,
           rep.distill_steps_skipped_empty);

    CHECK(rep.teacher_gate_positions_kept == 0u,
          "unreachable margin still keeps zero positions");
    CHECK(rep.distill_steps_skipped_empty > 0u &&
              rep.distill_steps_skipped_empty <= rep.steps_run,
          "empty steps are skipped (%zu of %zu)",
          rep.distill_steps_skipped_empty, rep.steps_run);
    CHECK(rep.student_bpc == rep.baseline_bpc,
          "the student is bit-identical to the baseline when nothing was kept");
    CHECK(rep.bpc_gain == 0.0 && rep.drift_gain == 0.0 &&
              rep.distill_gain == 0.0,
          "zero-kept no-op reports exact zero drift and gain "
          "(gain=%.6g drift=%.6g distill=%.6g)",
          rep.bpc_gain, rep.drift_gain, rep.distill_gain);
    CHECK(rc != 0, "a zero-kept run still fails the self-teacher gate");

    /* Default (flag off) retains the legacy non-distillation drift path. */
    WuBuWizardSelfTeacherConfig legacy = cfg;
    legacy.distill_empty_step_noop = 0u;
    WuBuWizardSelfTeacherReport lrep;
    memset(&lrep, 0, sizeof(lrep));
    (void)wubu_wizard_self_teacher_run(&legacy, &lrep);
    CHECK(lrep.distill_steps_skipped_empty == 0u,
          "legacy path does not report skipped empty steps");
    CHECK(lrep.student_bpc != lrep.baseline_bpc,
          "legacy zero-kept path still drifts the student "
          "(student=%.6f baseline=%.6f)",
          lrep.student_bpc, lrep.baseline_bpc);
}

static void test_compat_full_run(void)
{
    printf("[19] compatibility-gated run stays finite and accounted\n");
    WuBuWizardSelfTeacherConfig cfg;
    self_teacher_small_cfg(&cfg);
    cfg.teacher_gate_compatibility = 1u;
    cfg.min_bpc_gain = -1000.0;

    WuBuWizardSelfTeacherReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_self_teacher_run(&cfg, &rep);
    printf("    compat: rc=%d kept=%zu/%zu gain=%.6g\n",
           rc, rep.teacher_gate_positions_kept,
           rep.oracle_nll_positions, rep.bpc_gain);
    CHECK((rc == 0 && rep.teacher_gate_positions_kept > 0u) ||
              (rc != 0 && rep.teacher_gate_positions_kept == 0u),
          "run is consistent with the kept count (rc=%d kept=%zu)",
          rc, rep.teacher_gate_positions_kept);
    CHECK(rep.teacher_gate_positions_kept +
              rep.teacher_gate_positions_skipped == rep.oracle_nll_positions,
          "compatibility gate preserves kept+skipped accounting");
    CHECK(isfinite(rep.bpc_gain) && rep.feedback_leak_count == 0u,
          "compatibility-gated run is finite and leak-free");
}

static void test_oracle_target_row(void)
{
    printf("[20] hard oracle target row is a temperature-scaled one-hot\n");
    float row[8];
    for (uint32_t v = 0u; v < 8u; v++) row[v] = 123.0f;
    CHECK(wubu_wizard_self_teacher_oracle_target_row(row, 8u, 3u, 2.0, 40.0),
          "oracle target row built");
    CHECK(row[3] == 80.0f, "oracle byte peak scales with temperature (%.3f)",
          row[3]);
    bool others_zero = true;
    for (uint32_t v = 0u; v < 8u; v++) {
        if (v != 3u && row[v] != 0.0f) others_zero = false;
    }
    CHECK(others_zero, "every non-oracle logit is zero");
    CHECK(wubu_wizard_self_teacher_oracle_target_row(row, 8u, 3u, 2.0, 10.0),
          "oracle target row built with a non-default configured gap");
    CHECK(row[3] == 20.0f,
          "configured logit gap is honored, not hardcoded (%.3f)", row[3]);
    CHECK(!wubu_wizard_self_teacher_oracle_target_row(NULL, 8u, 3u, 2.0, 40.0),
          "NULL row fails closed");
    CHECK(!wubu_wizard_self_teacher_oracle_target_row(row, 8u, 8u, 2.0, 40.0),
          "out-of-vocabulary oracle byte fails closed");
    CHECK(!wubu_wizard_self_teacher_oracle_target_row(row, 8u, 3u, 0.0, 40.0),
          "zero temperature fails closed");
    CHECK(!wubu_wizard_self_teacher_oracle_target_row(row, 8u, 3u, NAN, 40.0),
          "non-finite temperature fails closed");
    CHECK(!wubu_wizard_self_teacher_oracle_target_row(row, 8u, 3u, 2.0, 0.0),
          "zero logit gap fails closed");
    CHECK(!wubu_wizard_self_teacher_oracle_target_row(row, 8u, 3u, 2.0, NAN),
          "non-finite logit gap fails closed");
    CHECK(!wubu_wizard_self_teacher_oracle_target_row(row, 8u, 3u, 1.0e-50, 40.0),
          "temperature whose logit peak underflows to zero fails closed");
    CHECK(!wubu_wizard_self_teacher_oracle_target_row(row, 8u, 3u, 1.0, 1.0e-50),
          "gap whose logit peak underflows to zero fails closed");

    WuBuWizardSelfTeacherConfig bad;
    wubu_wizard_self_teacher_default_cfg(&bad);
    bad.teacher_target_oracle = 1u;
    bad.oracle_target_gap = 0.0;
    WuBuWizardSelfTeacherReport badrep;
    memset(&badrep, 0, sizeof(badrep));
    CHECK(wubu_wizard_self_teacher_run(&bad, &badrep) != 0,
          "oracle mode rejects a non-positive configured gap");
}

/* Strict numeric regression for the Phase 21 Lane 21 seed-7 loss:
 * with the adapted recipe plus the compatibility gate and the empty-step no-op,
 * seed 7 regressed to bpc_gain = -0.0008304082648.  The hard oracle target
 * turns the same recipe into a positive matched gain on all five sweep seeds.
 * This test locks the exact seed-7 numbers. */
static void test_seed7_oracle_target_numeric(void)
{
    printf("[21] seed-7 adapted recipe with hard oracle targets is a win\n");
    WuBuWizardSelfTeacherConfig cfg;
    wubu_wizard_self_teacher_default_cfg(&cfg);
    cfg.distill_steps = 40u;
    cfg.batch_size = 8u;
    cfg.ce_warmup_steps = 60u;
    cfg.warmup_lr = 0.003;
    cfg.lr_warmup_steps = 4u;
    cfg.lr_max = 2.0e-5;
    cfg.lr_min = 2.0e-5;
    cfg.temperature = 2.0;
    cfg.max_trajectory_tokens = 4u;
    cfg.min_outcome_tokens = 2u;
    cfg.feedback_tokens = 3u;
    cfg.outcome_weight_base = 1.0;
    cfg.outcome_weight_scale = 0.5;
    cfg.outcome_weight_min = 0.0;
    cfg.outcome_weight_max = 2.0;
    cfg.teacher_gate_margin = 0.0;
    /* The all-on tiny default model (4.29 BPC after the 60-step warmup) cannot
     * clear the 3-rollout consensus gate, so it rejects every question.  The
     * consensus gate has dedicated coverage in test_consensus_full_run and
     * test_consensus_gate; this fixture exercises the hard-oracle target with
     * the single-rollout path, exactly like test_full_run above. */
    cfg.consensus_samples = 0u;
    cfg.consensus_threshold = 0.5;
    cfg.teacher_adapt_steps = 2u;
    cfg.teacher_adapt_lr = 3.0e-4;
    cfg.teacher_adapt_kl_weight = 1.0;
    cfg.teacher_gate_compatibility = 1u;
    cfg.distill_empty_step_noop = 1u;
    cfg.teacher_target_oracle = 1u;
    cfg.oracle_target_gap = 40.0;
    cfg.eval_tokens = 20000u;
    cfg.seed = 7u;
    cfg.min_bpc_gain = 0.0;
    cfg.drift_control = false;
    cfg.save_path = NULL;

    WuBuWizardSelfTeacherReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_wizard_self_teacher_run(&cfg, &rep);
    g_seed7_rep = rep;
    g_seed7_measured = true;
    printf("    seed7: rc=%d baseline=%.10f student=%.10f gain=%.10f "
           "kept=%zu/%zu\n",
           rc, rep.baseline_bpc, rep.student_bpc, rep.bpc_gain,
           rep.teacher_gate_positions_kept, rep.oracle_nll_positions);
    CHECK(rc == 0 && rep.status == 0, "seed-7 run passes the unweakened gate "
          "(rc=%d status=%d)", rc, rep.status);
    CHECK(fabs(rep.baseline_bpc - 4.2931282186) < 1.0e-6,
          "seed-7 baseline matches the documented all-on run (%.10f)",
          rep.baseline_bpc);
    CHECK(rep.bpc_gain >= 0.0, "seed-7 bpc_gain is a non-negative win "
          "(%.10f)", rep.bpc_gain);
    CHECK(fabs(rep.bpc_gain - 0.0014188556) < 1.0e-5,
          "seed-7 bpc_gain matches the measured fix (%.10f)", rep.bpc_gain);
    CHECK(rep.teacher_gate_positions_kept == 85u,
          "seed-7 keeps 85 gated oracle positions (got %zu)",
          rep.teacher_gate_positions_kept);
}

/* Parse one numeric row of the Lane 97 "measured before/after" table:
 *   | seed | arm | `baseline_bpc` | `student_bpc` | `bpc_gain` | `kept / positions` |
 * Returns false if the row is absent or malformed, so the doc test fails
 * closed instead of matching a number that merely appears somewhere. */
static bool parse_oracle_sweep_row(const char *section, int seed,
                                   const char *arm, double *baseline,
                                   double *student, double *gain,
                                   int *kept, int *positions)
{
    if (!section || !arm) return false;
    char needle[80];
    snprintf(needle, sizeof(needle), "| %d | %s |", seed, arm);
    const char *p = strstr(section, needle);
    if (!p) return false;
    const char *eol = strchr(p, '\n');
    size_t len = eol ? (size_t)(eol - p) : strlen(p);
    char line[256];
    if (len == 0u || len >= sizeof(line)) return false;
    memcpy(line, p, len);
    line[len] = '\0';
    int got_seed = 0;
    char arm_buf[32];
    double b = 0.0, s = 0.0, g = 0.0;
    int k = 0, pos = 0;
    int n = sscanf(line,
                   "| %d | %31s | `%lf` | `%lf` | `%lf` | `%d / %d` |",
                   &got_seed, arm_buf, &b, &s, &g, &k, &pos);
    if (n != 7 || got_seed != seed || strcmp(arm_buf, arm) != 0) return false;
    if (baseline) *baseline = b;
    if (student) *student = s;
    if (gain) *gain = g;
    if (kept) *kept = k;
    if (positions) *positions = pos;
    return true;
}

static void test_doc_truthfulness(void)
{
    printf("[9] seed-sweep docs record the remaining baseline losses\n");
    char *wt_doc = read_whole_file("docs/WIZARD_PRIVILEGED_SELF_TEACHER.md");
    char *readme = read_whole_file("README.md");
    CHECK(wt_doc != NULL, "docs/WIZARD_PRIVILEGED_SELF_TEACHER.md readable");
    CHECK(readme != NULL, "README.md readable");
    if (wt_doc) {
        /* Lane 97 numeric truthfulness: parse the table rows and recompute
         * bpc_gain from baseline/student instead of substring matching. */
        const char *l97 = strstr(
            wt_doc, "## Hard oracle targets for gated positions (Lane 97)");
        CHECK(l97 != NULL, "self-teacher doc has the Lane 97 section");
        if (l97) {
            const int sweep_seeds[5] = { 42, 43, 44, 7, 99 };
            for (int i = 0; i < 5; i++) {
                double bb = 0.0, bs = 0.0, bg = 0.0;
                int bk = 0, bp = 0;
                bool have_before = parse_oracle_sweep_row(
                    l97, sweep_seeds[i], "before", &bb, &bs, &bg, &bk, &bp);
                CHECK(have_before,
                      "Lane 97 doc has a numeric before row for seed %d",
                      sweep_seeds[i]);
                if (have_before) {
                    CHECK(fabs((bb - bs) - bg) < 1.0e-8,
                          "seed-%d before row is internally consistent "
                          "(baseline-student=%.10f gain=%.10f)",
                          sweep_seeds[i], bb - bs, bg);
                }
                if (sweep_seeds[i] == 7 && have_before) {
                    CHECK(fabs(bb - 0.9452495576) < 1.0e-8,
                          "doc seed-7 baseline matches the documented run "
                          "(%.10f)", bb);
                    CHECK(bg < 0.0 && fabs(bg + 0.0008304083) < 1.0e-9,
                          "doc seed-7 before gain is the confirmed loss "
                          "(%.10f)", bg);
                }
                double ab = 0.0, as = 0.0, ag = 0.0;
                int ak = 0, ap = 0;
                bool have_oracle = parse_oracle_sweep_row(
                    l97, sweep_seeds[i], "oracle", &ab, &as, &ag, &ak, &ap);
                CHECK(have_oracle,
                      "Lane 97 doc has a numeric oracle row for seed %d",
                      sweep_seeds[i]);
                if (have_oracle) {
                    CHECK(fabs((ab - as) - ag) < 1.0e-8,
                          "seed-%d oracle row is internally consistent "
                          "(baseline-student=%.10f gain=%.10f)",
                          sweep_seeds[i], ab - as, ag);
                    CHECK(ag >= 0.0,
                          "doc seed-%d oracle gain is non-negative (%.10f)",
                          sweep_seeds[i], ag);
                }
            }
            if (g_seed7_measured) {
                double hb = 0.0, hs = 0.0, hg = 0.0;
                int hk = 0, hp = 0;
                bool have = parse_oracle_sweep_row(
                    l97, 7, "oracle", &hb, &hs, &hg, &hk, &hp);
                CHECK(have, "seed-7 oracle row parseable for live cross-check");
                if (have) {
                    CHECK(fabs(hb - g_seed7_rep.baseline_bpc) < 1.0e-8,
                          "doc seed-7 baseline equals the live run "
                          "(doc=%.10f live=%.10f)", hb,
                          g_seed7_rep.baseline_bpc);
                    CHECK(fabs(hg - g_seed7_rep.bpc_gain) < 1.0e-8,
                          "doc seed-7 gain equals the live run "
                          "(doc=%.10f live=%.10f)", hg,
                          g_seed7_rep.bpc_gain);
                    CHECK((size_t)hk == g_seed7_rep.teacher_gate_positions_kept &&
                              (size_t)hp == g_seed7_rep.oracle_nll_positions,
                          "doc seed-7 kept/positions equals the live run "
                          "(doc=%d/%d live=%zu/%zu)", hk, hp,
                          g_seed7_rep.teacher_gate_positions_kept,
                          g_seed7_rep.oracle_nll_positions);
                }
            }
            CHECK(strstr(l97, "at the same Pareto position") == NULL,
                  "doc makes no unsupported 'same Pareto position' claim");
        }
        CHECK(strstr(wt_doc, "-0.001490430") != NULL,
              "self-teacher doc records the seed-43 baseline loss");
        CHECK(strstr(wt_doc, "-0.000093462") != NULL,
              "self-teacher doc records the seed-44 baseline loss");
        CHECK(strstr(wt_doc, "every seed") == NULL,
              "self-teacher doc makes no 'every seed' overclaim");
        CHECK(strstr(wt_doc, "zero-kept") != NULL,
              "self-teacher doc records the zero-kept control");
        CHECK(strstr(wt_doc, "drift_gain") != NULL &&
                  strstr(wt_doc, "distill_gain") != NULL,
              "self-teacher doc separates drift from distillation");
        CHECK(strstr(wt_doc, "CONFIRMED_WEAKNESS") != NULL,
              "self-teacher doc records the remaining losses as confirmed");
        CHECK(strstr(wt_doc, "consensus_threshold") != NULL &&
                  strstr(wt_doc, "+0.003032532262") != NULL &&
                  strstr(wt_doc, "-0.005329191841") != NULL &&
                  strstr(wt_doc, "-0.002154107729") != NULL,
              "self-teacher doc records exact consensus before/after numbers");
        CHECK(strstr(wt_doc, "2602.20574") != NULL &&
                  strstr(wt_doc, "2601.18734") != NULL,
              "self-teacher doc cites the GATES and OPSD sources");
        CHECK(strstr(wt_doc, "teacher_adapt_steps") != NULL &&
                  strstr(wt_doc, "teacher_adapt_kl_weight") != NULL &&
                  strstr(wt_doc, "+0.00619722746") != NULL &&
                  strstr(wt_doc, "+0.001360536827") != NULL,
              "self-teacher doc records the teacher-adaptation config and numbers");
        CHECK(strstr(wt_doc, "2602.04942") != NULL &&
                  strstr(wt_doc, "2608.08726") != NULL,
              "self-teacher doc cites the pi-Distill and PAST sources");
        CHECK(strstr(wt_doc, "not** a default win") != NULL ||
                  strstr(wt_doc, "CONFIRMED_WEAKNESS (Phase 21 Lane 16)") != NULL,
              "self-teacher doc marks adaptation as a confirmed weakness");
        CHECK(strstr(wt_doc, "teacher_gate_compatibility") != NULL &&
                  strstr(wt_doc, "distill_empty_step_noop") != NULL &&
                  strstr(wt_doc, "+0.0070202611") != NULL &&
                  strstr(wt_doc, "-0.0008304083") != NULL &&
                  strstr(wt_doc, "2611.13680") != NULL &&
                  strstr(wt_doc, "2611.36826") != NULL &&
                  strstr(wt_doc, "CONFIRMED_WEAKNESS (Phase 21 Lane 21)") != NULL,
              "self-teacher doc records the Lane 21 fix, sources and seed-7 loss");
        CHECK(strstr(wt_doc, "teacher_target_oracle") != NULL &&
                  strstr(wt_doc, "2606.10385") != NULL &&
                  strstr(wt_doc, "2609.25623") != NULL &&
                  strstr(wt_doc, "+0.0020673432") != NULL &&
                  strstr(wt_doc, "-0.0008304083") != NULL,
              "self-teacher doc records the Lane 97 hard-oracle fix and sources");
    }
    if (readme) {
        CHECK(strstr(readme, "-0.001490430") != NULL,
              "README records the seed-43 baseline loss");
        CHECK(strstr(readme, "-0.000093462") != NULL,
              "README records the seed-44 baseline loss");
        CHECK(strstr(readme, "every seed") == NULL,
              "README makes no 'every seed' overclaim");
        CHECK(strstr(readme, "drift_gain") != NULL &&
                  strstr(readme, "distill_gain") != NULL,
              "README separates drift from distillation");
        CHECK(strstr(readme, "consensus_threshold") != NULL &&
                  strstr(readme, "-0.005329191841") != NULL &&
                  strstr(readme, "-0.002154107729") != NULL,
              "README records the consensus losses honestly");
        CHECK(strstr(readme, "teacher_adapt_steps") != NULL &&
                  strstr(readme, "+0.00619722746") != NULL &&
                  strstr(readme, "+0.001360536827") != NULL,
              "README records the teacher-adaptation sweep honestly");
        CHECK(strstr(readme, "teacher-gate-compatibility") != NULL &&
                  strstr(readme, "distill-empty-step-noop") != NULL &&
                  strstr(readme, "+0.0070202611") != NULL &&
                  strstr(readme, "-0.0008304083") != NULL,
              "README records the Lane 21 compatibility fix and seed-7 loss");
        CHECK(strstr(readme, "teacher-target-oracle") != NULL &&
                  strstr(readme, "+0.0020673432") != NULL &&
                  strstr(readme, "-0.0008304083") != NULL,
              "README records the Lane 97 hard-oracle fix and seed-7 win");
    }
    free(wt_doc);
    free(readme);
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
    test_consensus_gate();
    test_full_run(tmpdir);
    test_sampled_marker_is_not_a_leak();
    test_tainted_prompt_aborts(tmpdir);
    test_consensus_full_run(tmpdir);
    test_gate_fail_closed(tmpdir);
    test_gate_val_independent(tmpdir);
    test_teacher_adapt_disabled();
    test_teacher_adapt_accept_and_isolation();
    test_teacher_adapt_rollback();
    test_teacher_adapt_invalid_config();
    test_teacher_adapt_full_run();
    test_target_compatible();
    test_empty_step_noop(tmpdir);
    test_compat_full_run();
    test_oracle_target_row();
    test_seed7_oracle_target_numeric();
    test_doc_truthfulness();

    char rm[600];
    snprintf(rm, sizeof(rm), "rm -rf %s", tmpdir);
    if (system(rm) == 0) {}

    printf("test_wizard_self_teacher: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

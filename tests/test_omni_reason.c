/*
 * test_omni_reason.c -- Focused deterministic tests for OMNI-079 .. OMNI-098.
 * Pure C11. Builds with -O2 -Wall -Wextra -Werror and ASan+UBSan+LSan.
 */
#include "wubu_omni_reason.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                 \
    do {                                                                       \
        double a_ = (actual);                                                  \
        double e_ = (expected);                                                \
        if (fabs(a_ - e_) <= (tol)) {                                          \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

static int all_finite(const double *x, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static void put_be16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)((v >> 8) & 0xFFu);
    p[1] = (uint8_t)(v & 0xFFu);
}

static void put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static void put_le16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-079: per-modality Z-loss and logit softcap
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_079(void)
{
    WuBuReasonHeadCfg text_cfg;
    WuBuReasonHeadCfg vision_cfg;
    wubu_reason_head_default_cfg(&text_cfg);
    wubu_reason_head_default_cfg(&vision_cfg);
    text_cfg.z_loss_weight = 1.0e-4;
    text_cfg.logit_softcap = 30.0;
    vision_cfg.z_loss_weight = 5.0e-3;
    vision_cfg.logit_softcap = 8.0;

    const double logits[4] = {1.0, 2.0, 3.0, 4.0};
    double z_text = wubu_reason_z_loss(logits, 4, &text_cfg);
    double z_vision = wubu_reason_z_loss(logits, 4, &vision_cfg);
    CHECK(isfinite(z_text) && isfinite(z_vision), "OMNI-079 z-loss finite");
    CHECK(z_text > 0.0, "OMNI-079 text z-loss positive");
    CHECK(z_vision > z_text, "OMNI-079 per-modality z-loss weights differ");

    double capped[3] = {100.0, -100.0, 0.5};
    CHECK(wubu_reason_softcap(capped, 3, vision_cfg.logit_softcap) == 0,
          "OMNI-079 softcap returns success");
    CHECK(capped[0] > 0.0 && capped[0] < vision_cfg.logit_softcap,
          "OMNI-079 softcap bounds positive logits");
    CHECK(capped[1] < 0.0 && capped[1] > -vision_cfg.logit_softcap,
          "OMNI-079 softcap bounds negative logits");
    CHECK(all_finite(capped, 3), "OMNI-079 softcap outputs finite");
    CHECK_NEAR(capped[2], vision_cfg.logit_softcap *
               tanh(0.5 / vision_cfg.logit_softcap), 1e-12,
               "OMNI-079 softcap exact small-logit transform");
    CHECK(wubu_reason_softcap_scalar(4.0, 8.0) > wubu_reason_softcap_scalar(2.0, 8.0),
          "OMNI-079 softcap monotone");
    CHECK(wubu_reason_softcap_scalar(7.0, 0.0) == 7.0,
          "OMNI-079 zero cap disables softcap");

    printf("[metric] OMNI-079 z_text=%.6f z_vision=%.6f capped0=%.4f\n",
           z_text, z_vision, capped[0]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-080: Transfusion AR + flow-matching balancer
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_080(void)
{
    WuBuReasonFlowCfg cfg;
    wubu_reason_flow_default_cfg(&cfg);
    uint64_t rng = 12345;
    int in_range = 1;
    double t_sum = 0.0;
    for (int i = 0; i < 200; i++) {
        double t = wubu_reason_flow_sample_timestep(&cfg, &rng);
        if (t < cfg.timestep_eps || t > 1.0 - cfg.timestep_eps) {
            in_range = 0;
        }
        t_sum += t;
    }
    CHECK(in_range, "OMNI-080 logit-normal timesteps stay in (eps, 1-eps)");
    CHECK(t_sum / 200.0 > 0.2 && t_sum / 200.0 < 0.8,
          "OMNI-080 timestep samples centered");

    const double target[2] = {1.0, 2.0};
    const double pred[2] = {1.0, 3.0};
    double flow = wubu_reason_flow_matching_loss(target, pred, 2);
    CHECK(isfinite(flow), "OMNI-080 flow matching loss finite");
    CHECK_NEAR(flow, 0.5, 1e-12, "OMNI-080 flow matching MSE");

    double lambda = wubu_reason_flow_lambda(&cfg, 2.0, 0.5);
    double lambda_expected = cfg.lambda_target *
        (2.0 + cfg.variance_floor) / (0.5 + cfg.variance_floor);
    CHECK(isfinite(lambda) && lambda > 0.0, "OMNI-080 lambda finite positive");
    CHECK_NEAR(lambda, lambda_expected, 1e-12,
               "OMNI-080 variance-normalized lambda");
    CHECK_NEAR(lambda * flow, 2.0, 1e-5,
               "OMNI-080 lambda equalizes AR and flow scales");

    double ema = wubu_reason_flow_observe(&cfg, 1.0);
    CHECK_NEAR(ema, 1.0, 1e-12, "OMNI-080 flow EMA initializes");
    ema = wubu_reason_flow_observe(&cfg, 0.5);
    CHECK_NEAR(ema, 0.95, 1e-12, "OMNI-080 flow EMA updates");
    double combined = wubu_reason_transfusion_loss(2.0, 0.5, lambda);
    CHECK_NEAR(combined, 2.0 + lambda * 0.5, 1e-12,
               "OMNI-080 combined loss");

    printf("[metric] OMNI-080 flow=%.6f lambda=%.6f ema=%.4f\n",
           flow, lambda, ema);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-081: stochastic per-sample modality dropout
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_081(void)
{
    WuBuReasonDropoutCfg cfg;
    wubu_reason_dropout_default_cfg(&cfg, 4);
    cfg.rate[WUBU_REASON_MOD_TEXT] = 0.0;
    cfg.rate[WUBU_REASON_MOD_IMAGE] = 0.5;
    cfg.rate[WUBU_REASON_MOD_ZEPHYR] = 0.5;
    cfg.rate[WUBU_REASON_MOD_AUDIO] = 0.5;

    const uint8_t present[6] = {1, 1, 1, 1, 0, 0};
    uint64_t rng = cfg.seed;
    int drops_seen = 0;
    int masks_valid = 1;
    int always_present_kept = 1;
    for (int s = 0; s < 128; s++) {
        uint8_t keep[6];
        uint8_t drop[6];
        uint32_t kept = wubu_reason_modality_dropout_sample(
            &cfg, (uint32_t)s, present, &rng, keep, drop);
        if (kept < 1) {
            always_present_kept = 0;
        }
        for (uint32_t m = 0; m < cfg.n_modalities; m++) {
            if (keep[m] && drop[m]) {
                masks_valid = 0;
            }
            if (!present[m] && (keep[m] || drop[m])) {
                masks_valid = 0;
            }
        }
        if (!keep[WUBU_REASON_MOD_TEXT]) {
            always_present_kept = 0;
        }
        if (drop[WUBU_REASON_MOD_IMAGE] || drop[WUBU_REASON_MOD_ZEPHYR] ||
            drop[WUBU_REASON_MOD_AUDIO]) {
            drops_seen = 1;
        }
    }
    CHECK(masks_valid, "OMNI-081 dropout masks are mutually exclusive");
    CHECK(always_present_kept, "OMNI-081 text with zero rate always kept");
    CHECK(drops_seen, "OMNI-081 stochastic drops occur");

    const uint8_t only_image[6] = {0, 1, 0, 0, 0, 0};
    int keep_one = 1;
    for (int s = 0; s < 64; s++) {
        uint8_t keep[6];
        uint8_t drop[6];
        wubu_reason_modality_dropout_sample(&cfg, (uint32_t)s, only_image,
                                            &rng, keep, drop);
        if (!keep[WUBU_REASON_MOD_IMAGE]) {
            keep_one = 0;
        }
    }
    CHECK(keep_one, "OMNI-081 keep_at_least_one holds for single modality");

    const double full[3] = {1.0, 2.0, 3.0};
    const double partial[3] = {1.0, 4.0, 3.0};
    double penalty = wubu_reason_missing_modality_penalty(full, partial, 3, 2.0);
    CHECK_NEAR(penalty, 4.0 / 3.0, 1e-12,
               "OMNI-081 missing-modality penalty");
    CHECK_NEAR(wubu_reason_missing_modality_penalty(full, full, 3, 2.0), 0.0,
               1e-12, "OMNI-081 zero penalty when partial is not worse");

    printf("[metric] OMNI-081 penalty=%.6f drops_seen=%d\n", penalty, drops_seen);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-082: progressive four-stage curriculum
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_082(void)
{
    WuBuReasonCurriculumCfg cfg;
    wubu_reason_curriculum_default_cfg(&cfg);
    CHECK(wubu_reason_curriculum_stage(0.0, &cfg) == 0,
          "OMNI-082 progress 0 in stage 0");
    CHECK(wubu_reason_curriculum_stage(0.149, &cfg) == 0,
          "OMNI-082 stage 0 upper bound");
    CHECK(wubu_reason_curriculum_stage(0.15, &cfg) == 1,
          "OMNI-082 stage 1 begins at boundary");
    CHECK(wubu_reason_curriculum_stage(0.35, &cfg) == 2,
          "OMNI-082 stage 2 begins at boundary");
    CHECK(wubu_reason_curriculum_stage(0.75, &cfg) == 3,
          "OMNI-082 stage 3 begins at boundary");
    CHECK(wubu_reason_curriculum_stage(1.0, &cfg) == 3,
          "OMNI-082 completed progress stays in final stage");

    WuBuReasonCurriculumPlan plan;
    CHECK(wubu_reason_curriculum_plan(0.05, &cfg, &plan) == 0,
          "OMNI-082 stage-0 plan");
    CHECK(plan.stage == 0, "OMNI-082 stage-0 index");
    CHECK(plan.vision_lr_mult == 0.0,
          "OMNI-082 vision frozen during text foundation");
    CHECK_NEAR(plan.mix[WUBU_REASON_MOD_TEXT], 0.85, 1e-12,
               "OMNI-082 stage-0 text mix");

    CHECK(wubu_reason_curriculum_plan(0.20, &cfg, &plan) == 0,
          "OMNI-082 alignment plan");
    CHECK(plan.stage == 1, "OMNI-082 alignment stage index");
    CHECK_NEAR(plan.backbone_lr_mult, 0.2, 1e-12,
               "OMNI-082 reduced backbone LR during alignment");
    CHECK_NEAR(plan.vision_lr_mult, 1.0, 1e-12,
               "OMNI-082 full LR on projector during alignment");

    double mix_sum = 0.0;
    for (uint32_t m = 0; m < WUBU_REASON_MAX_MODALITIES; m++) {
        mix_sum += plan.mix[m];
    }
    CHECK_NEAR(mix_sum, 1.0, 1e-9, "OMNI-082 modality mix sums to one");

    printf("[metric] OMNI-082 stage1_backbone=%.3f stage1_vision=%.3f mix=%.6f\n",
           plan.backbone_lr_mult, plan.vision_lr_mult, mix_sum);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-083: per-modality ZClip adaptive spike detection
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_083(void)
{
    WuBuReasonZClipCfg cfg;
    wubu_reason_zclip_default_cfg(&cfg, 4);
    WuBuReasonZClip st;
    wubu_reason_zclip_init(&st, &cfg);

    int steady_clip_ok = 1;
    for (int i = 0; i < 8; i++) {
        for (uint32_t m = 0; m < 4; m++) {
            double clip = wubu_reason_zclip_update(&st, m, 1.0);
            if (clip < 1.0 - 1e-9) {
                steady_clip_ok = 0;
            }
        }
    }
    CHECK(steady_clip_ok, "OMNI-083 steady stream not clipped");

    double audio_before = st.ema[WUBU_REASON_MOD_AUDIO];
    double text_before = st.ema[WUBU_REASON_MOD_TEXT];
    double text_clip = wubu_reason_zclip_update(&st, WUBU_REASON_MOD_TEXT, 1.0);
    double spike_clip = wubu_reason_zclip_update(&st, WUBU_REASON_MOD_AUDIO, 100.0);
    CHECK(text_clip > 0.99, "OMNI-083 normal modality unaffected by peer spike");
    CHECK(spike_clip < 0.2, "OMNI-083 audio spike clipped locally");
    CHECK(spike_clip >= cfg.clip_floor - 1e-12,
          "OMNI-083 clip floor respected");
    CHECK(st.ema[WUBU_REASON_MOD_TEXT] < text_before + 0.5,
          "OMNI-083 text EMA not polluted by audio spike");
    CHECK(fabs(st.ema[WUBU_REASON_MOD_AUDIO] - audio_before) < 1.0,
          "OMNI-083 clipped audio EMA stays near baseline");
    double recovery = wubu_reason_zclip_update(&st, WUBU_REASON_MOD_TEXT, 1.0);
    CHECK_NEAR(recovery, 1.0, 1e-9, "OMNI-083 normal stream recovers");

    printf("[metric] OMNI-083 spike_clip=%.6f recovered=%.6f\n",
           spike_clip, recovery);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-084: parameter-group LR schedule
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_084(void)
{
    WuBuReasonGroupLrCfg cfg;
    wubu_reason_group_lr_default_cfg(&cfg);
    cfg.mult[WUBU_REASON_GROUP_VISION] = 2.0;
    cfg.unfreeze_step[WUBU_REASON_GROUP_VISION] = 10;
    cfg.warmup_steps[WUBU_REASON_GROUP_VISION] = 20;

    CHECK_NEAR(wubu_reason_group_lr_mult(&cfg, WUBU_REASON_GROUP_BACKBONE, 0),
               1.0, 1e-12, "OMNI-084 backbone active at step 0");
    CHECK_NEAR(wubu_reason_group_lr_mult(&cfg, WUBU_REASON_GROUP_VISION, 9),
               0.0, 1e-12, "OMNI-084 vision frozen before unfreeze");
    CHECK_NEAR(wubu_reason_group_lr_mult(&cfg, WUBU_REASON_GROUP_VISION, 10),
               0.0, 1e-12, "OMNI-084 vision unfreezes from zero");
    CHECK_NEAR(wubu_reason_group_lr_mult(&cfg, WUBU_REASON_GROUP_VISION, 20),
               1.0, 1e-12, "OMNI-084 vision midpoint of warmup");
    CHECK_NEAR(wubu_reason_group_lr_mult(&cfg, WUBU_REASON_GROUP_VISION, 30),
               2.0, 1e-12, "OMNI-084 vision reaches target multiplier");
    CHECK_NEAR(wubu_reason_group_lr_mult(&cfg, WUBU_REASON_GROUP_VISION, 99),
               2.0, 1e-12, "OMNI-084 vision multiplier persists");
    CHECK_NEAR(wubu_reason_group_lr(&cfg, WUBU_REASON_GROUP_VISION, 30, 1.0e-3),
               2.0e-3, 1e-15, "OMNI-084 group LR scales base LR");

    printf("[metric] OMNI-084 vision mult warmup=(%.2f, %.2f, %.2f)\n",
           wubu_reason_group_lr_mult(&cfg, WUBU_REASON_GROUP_VISION, 15),
           wubu_reason_group_lr_mult(&cfg, WUBU_REASON_GROUP_VISION, 20),
           wubu_reason_group_lr_mult(&cfg, WUBU_REASON_GROUP_VISION, 30));
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-085: Muon routing for conv kernels and heads
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_085(void)
{
    WuBuReasonMuonCfg cfg;
    wubu_reason_muon_default_cfg(&cfg);
    cfg.ns_iters = 12;

    WuBuReasonTensorSpec conv = {4, {32, 16, 3, 3}, false};
    WuBuReasonTensorSpec small = {4, {8, 4, 3, 3}, false};
    WuBuReasonTensorSpec matrix = {2, {64, 64, 0, 0}, false};
    WuBuReasonTensorSpec head = {2, {1000, 64, 0, 0}, true};
    WuBuReasonTensorSpec vec = {1, {64, 0, 0, 0}, false};

    CHECK(wubu_reason_muon_route(&conv, &cfg) == WUBU_REASON_ROUTE_MUON_CONV,
          "OMNI-085 large conv kernel routed to Muon");
    CHECK(wubu_reason_muon_route(&small, &cfg) == WUBU_REASON_ROUTE_ADAMW,
          "OMNI-085 small stem routed to AdamW");
    CHECK(wubu_reason_muon_route(&matrix, &cfg) == WUBU_REASON_ROUTE_MUON_MATRIX,
          "OMNI-085 hidden matrix routed to Muon");
    CHECK(wubu_reason_muon_route(&head, &cfg) == WUBU_REASON_ROUTE_MUON_HEAD,
          "OMNI-085 modality head routed to Muon head");
    CHECK(wubu_reason_muon_route(&vec, &cfg) == WUBU_REASON_ROUTE_ADAMW,
          "OMNI-085 1D vector routed to AdamW");

    double kernel[2 * 2 * 2 * 2];
    for (size_t i = 0; i < 16; i++) {
        kernel[i] = (double)i;
    }
    double reshaped[16];
    CHECK(wubu_reason_muon_reshape_conv(kernel, 2, 2, 2, 2, reshaped) == 0,
          "OMNI-085 conv reshape succeeds");
    int reshape_ok = 1;
    for (size_t i = 0; i < 16; i++) {
        if (reshaped[i] != kernel[i]) {
            reshape_ok = 0;
        }
    }
    CHECK(reshape_ok, "OMNI-085 conv row-major reshape preserves layout");

    const double mat[4 * 2] = {1.0, 0.2, 0.5, -0.3, 0.1, 0.9, -0.7, 0.4};
    double ortho[4 * 2];
    CHECK(wubu_reason_muon_orthogonalize(mat, 4, 2, &cfg, ortho) == 0,
          "OMNI-085 Newton-Schulz succeeds");
    double gram[2 * 2];
    for (size_t a = 0; a < 2; a++) {
        for (size_t b = 0; b < 2; b++) {
            double acc = 0.0;
            for (size_t r = 0; r < 4; r++) {
                acc += ortho[r * 2 + a] * ortho[r * 2 + b];
            }
            gram[a * 2 + b] = acc;
        }
    }
    CHECK(all_finite(ortho, 8u), "OMNI-085 ortho output finite");
    CHECK_NEAR(gram[0], 1.0, 1e-6, "OMNI-085 ortho gram diag 0");
    CHECK_NEAR(gram[3], 1.0, 1e-6, "OMNI-085 ortho gram diag 1");
    CHECK_NEAR(gram[1], 0.0, 1e-6, "OMNI-085 ortho gram offdiag");

    const double ref[2] = {2.0, -2.0};
    const double rep[2] = {1.0, 1.0};
    double rms_scale = wubu_reason_muon_rms_scale(ref, 2, rep, 2, &cfg);
    CHECK_NEAR(rms_scale, 2.0, 1e-12, "OMNI-085 RMS-matched scaling");

    printf("[metric] OMNI-085 ortho_err=%.3e rms_scale=%.4f\n",
           fabs(gram[1]) > fabs(gram[0] - 1.0) ? fabs(gram[1])
                                               : fabs(gram[0] - 1.0),
           rms_scale);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-086: replay floor and DoReMi
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_086(void)
{
    WuBuReasonDoReMiCfg cfg;
    wubu_reason_doremi_default_cfg(&cfg);
    cfg.eta = 0.5;
    WuBuReasonDoReMi st;
    const double initial[3] = {0.2, 0.5, 0.3};
    CHECK(wubu_reason_doremi_init(&st, 3, initial, &cfg) == 0,
          "OMNI-086 DoReMi init");
    const double excess[3] = {0.0, 2.0, 0.0};
    CHECK(wubu_reason_doremi_update(&st, excess) == 0,
          "OMNI-086 DoReMi update");
    CHECK(st.weight[WUBU_REASON_MOD_IMAGE] > initial[WUBU_REASON_MOD_IMAGE],
          "OMNI-086 hard modality weight increases");
    double sum = st.weight[0] + st.weight[1] + st.weight[2];
    CHECK_NEAR(sum, 1.0, 1e-9, "OMNI-086 DoReMi weights renormalized");
    int clamped = 1;
    for (uint32_t m = 0; m < 3; m++) {
        if (st.weight[m] < cfg.weight_floor - 1e-12 ||
            st.weight[m] > cfg.weight_ceil + 1e-12) {
            clamped = 0;
        }
    }
    CHECK(clamped, "OMNI-086 DoReMi clamp bounds respected");

    double mix[3] = {0.05, 0.60, 0.35};
    CHECK(wubu_reason_enforce_replay_floor(mix, 3, WUBU_REASON_MOD_TEXT, 0.25) == 0,
          "OMNI-086 replay floor succeeds");
    CHECK_NEAR(mix[WUBU_REASON_MOD_TEXT], 0.25, 1e-12,
               "OMNI-086 text floor enforced");
    CHECK_NEAR(mix[0] + mix[1] + mix[2], 1.0, 1e-12,
               "OMNI-086 replay mix sums to one");
    CHECK(mix[1] > mix[2], "OMNI-086 non-anchor proportions preserved");
    double zero_mix[3] = {0.0, 0.0, 0.0};
    CHECK(wubu_reason_enforce_replay_floor(zero_mix, 3, 0, 0.25) == -1,
          "OMNI-086 rejects empty mix");

    printf("[metric] OMNI-086 image_w=%.4f replay_text=%.3f\n",
           st.weight[WUBU_REASON_MOD_IMAGE], mix[0]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-087: modality-aware microbatch accumulation
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_087(void)
{
    const uint32_t tokens[3] = {400, 300, 100};
    WuBuReasonMicroBatch plan[8];
    int n = wubu_reason_microbatch_plan(8, tokens, 3, 128, plan, 8);
    CHECK(n == 8, "OMNI-087 plan fills all microbatch slots");
    uint32_t counts[3] = {0, 0, 0};
    uint32_t sums[3] = {0, 0, 0};
    int cap_ok = 1;
    for (int i = 0; i < n; i++) {
        if (plan[i].token_count == 0 || plan[i].token_count > 128 ||
            plan[i].modality >= 3) {
            cap_ok = 0;
        }
        counts[plan[i].modality]++;
        sums[plan[i].modality] += plan[i].token_count;
    }
    CHECK(cap_ok, "OMNI-087 chunk target respected");
    CHECK(counts[0] == 4 && counts[1] == 3 && counts[2] == 1,
          "OMNI-087 slots proportional to modality tokens");
    CHECK(sums[0] == tokens[0] && sums[1] == tokens[1] && sums[2] == tokens[2],
          "OMNI-087 token budgets fully covered");
    CHECK(counts[0] > 0 && counts[1] > 0 && counts[2] > 0,
          "OMNI-087 every modality present in macro-step");

    const uint32_t few[3] = {100, 200, 300};
    WuBuReasonMicroBatch plan2[2];
    int n2 = wubu_reason_microbatch_plan(2, few, 3, 128, plan2, 2);
    CHECK(n2 == 2, "OMNI-087 fewer slots than modalities handled");
    CHECK(plan2[0].modality != plan2[1].modality,
          "OMNI-087 distinct modalities when slots are limited");

    const uint32_t zeros[3] = {0, 0, 0};
    CHECK(wubu_reason_microbatch_plan(4, zeros, 3, 128, plan, 8) == 0,
          "OMNI-087 zero budgets yield no microbatches");
    CHECK(wubu_reason_microbatch_plan(8, tokens, 3, 128, plan, 4) == -1,
          "OMNI-087 rejects insufficient plan capacity");

    printf("[metric] OMNI-087 chunks=(%u,%u,%u) tokens=(%u,%u,%u)\n",
           counts[0], counts[1], counts[2], sums[0], sums[1], sums[2]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-088: per-modality EMA decay
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_088(void)
{
    WuBuReasonEmaCfg cfg;
    wubu_reason_ema_default_cfg(&cfg);
    double d_text = wubu_reason_ema_decay(&cfg, WUBU_REASON_MOD_TEXT);
    double d_image = wubu_reason_ema_decay(&cfg, WUBU_REASON_MOD_IMAGE);
    double d_audio = wubu_reason_ema_decay(&cfg, WUBU_REASON_MOD_AUDIO);
    CHECK_NEAR(d_text, cfg.base_decay, 1e-12, "OMNI-088 backbone EMA decay");
    CHECK(d_image < d_text, "OMNI-088 vision adapter decays faster");
    CHECK(d_audio < d_text, "OMNI-088 audio adapter decays faster");
    WuBuReasonEmaCfg fast = cfg;
    fast.adapter_multiplier = 1000.0;
    CHECK_NEAR(wubu_reason_ema_decay(&fast, WUBU_REASON_MOD_IMAGE),
               cfg.min_decay, 1e-12, "OMNI-088 EMA floor enforced");

    double shadow[2] = {0.0, 0.0};
    const double param[2] = {1.0, 2.0};
    CHECK(wubu_reason_ema_update(shadow, param, 2, 0.9) == 0,
          "OMNI-088 EMA update succeeds");
    CHECK_NEAR(shadow[0], 0.1, 1e-12, "OMNI-088 shadow first update");
    const double param2[2] = {2.0, 4.0};
    wubu_reason_ema_update(shadow, param2, 2, 0.9);
    CHECK_NEAR(shadow[0], 0.29, 1e-12, "OMNI-088 shadow second update");

    printf("[metric] OMNI-088 decay_text=%.6f decay_image=%.6f shadow=%.4f\n",
           d_text, d_image, shadow[0]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-089: codebook perplexity, reseed, phase collapse
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_089(void)
{
    WuBuReasonCodecCfg cfg;
    wubu_reason_codec_default_cfg(&cfg);

    uint32_t uniform[100];
    for (size_t i = 0; i < 100; i++) {
        uniform[i] = (uint32_t)(i % 4);
    }
    double perp = wubu_reason_codebook_perplexity(uniform, 100, 4);
    CHECK_NEAR(perp, 4.0, 1e-9, "OMNI-089 uniform codebook perplexity");

    uint32_t collapsed[100];
    for (size_t i = 0; i < 100; i++) {
        collapsed[i] = 0;
    }
    double dead_perp = wubu_reason_codebook_perplexity(collapsed, 100, 4);
    CHECK_NEAR(dead_perp, 1.0, 1e-9, "OMNI-089 dead codebook perplexity");

    double centroids[4 * 2] = {1, 1, 2, 2, 3, 3, 4, 4};
    const uint32_t usage[4] = {5, 0, 3, 0};
    const double pool[2 * 2] = {9.0, 8.0, 7.0, 6.0};
    uint32_t reseeded = 0;
    int r = wubu_reason_codebook_reseed(centroids, 4, 2, usage, pool, 2,
                                        &cfg, &reseeded);
    CHECK(r == 2 && reseeded == 2, "OMNI-089 two dead centroids reseeded");
    CHECK(centroids[0] == 1.0 && centroids[1] == 1.0,
          "OMNI-089 live centroids untouched");
    CHECK(centroids[4] == 3.0 && centroids[5] == 3.0,
          "OMNI-089 used centroid preserved");
    int reseed_pool_ok = 1;
    for (size_t c = 0; c < 4; c++) {
        if (usage[c] == 0) {
            double v0 = centroids[c * 2];
            double v1 = centroids[c * 2 + 1];
            if (!((v0 == 9.0 && v1 == 8.0) || (v0 == 7.0 && v1 == 6.0))) {
                reseed_pool_ok = 0;
            }
        }
    }
    CHECK(reseed_pool_ok, "OMNI-089 reseeded centroids come from pool");

    double flat_angles[64];
    for (int i = 0; i < 64; i++) {
        flat_angles[i] = 0.5;
    }
    double rbar_flat = wubu_reason_circular_rbar(flat_angles, 64);
    CHECK_NEAR(rbar_flat, 1.0, 1e-9, "OMNI-089 constant phase has R_bar=1");
    double spread_angles[64];
    for (int i = 0; i < 64; i++) {
        spread_angles[i] = (double)i * 2.0 * 3.14159265358979323846 / 64.0;
    }
    double rbar_spread = wubu_reason_circular_rbar(spread_angles, 64);
    CHECK(rbar_spread < 0.1, "OMNI-089 spread phase has small R_bar");

    WuBuReasonCollapseReport report;
    CHECK(wubu_reason_collapse_probe(collapsed, 100, 4, flat_angles, 64,
                                     &cfg, &report) == 0,
          "OMNI-089 collapse probe runs");
    CHECK(report.codebook_dead, "OMNI-089 detects dead codebook");
    CHECK(report.phase_collapsed, "OMNI-089 detects phase collapse");
    CHECK(report.rollback_alert, "OMNI-089 raises rollback alert");
    CHECK(wubu_reason_collapse_probe(uniform, 100, 4, spread_angles, 64,
                                     &cfg, &report) == 0,
          "OMNI-089 healthy probe runs");
    CHECK(!report.codebook_dead && !report.phase_collapsed &&
          !report.rollback_alert, "OMNI-089 healthy batch not flagged");
    CHECK(wubu_reason_phase_collapse_probe(flat_angles, 64, &cfg, NULL) == 1,
          "OMNI-089 phase probe reports collapse");

    printf("[metric] OMNI-089 perp=%.4f dead=%.4f rbar=(%.4f,%.4f) reseeded=%u\n",
           perp, dead_perp, rbar_flat, rbar_spread, reseeded);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-090: conformal-aware hyperbolic gradient clipping
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_090(void)
{
    const double center[2] = {0.3, 0.4};
    const double boundary[2] = {0.9, 0.0};
    double lambda_center = wubu_reason_conformal_factor(1.0, center, 2);
    double lambda_boundary = wubu_reason_conformal_factor(1.0, boundary, 2);
    CHECK(isfinite(lambda_center) && isfinite(lambda_boundary),
          "OMNI-090 conformal factors finite");
    CHECK_NEAR(lambda_center, 2.0 / 0.75, 1e-12, "OMNI-090 conformal center");
    CHECK_NEAR(lambda_boundary, 2.0 / 0.19, 1e-12,
               "OMNI-090 conformal near boundary");
    CHECK(lambda_boundary > lambda_center,
          "OMNI-090 conformal factor grows near boundary");

    double scale_center = wubu_reason_conformal_clip_scale(1.0, center, 2,
                                                           4.0, 20.0);
    double scale_boundary = wubu_reason_conformal_clip_scale(1.0, boundary, 2,
                                                             4.0, 20.0);
    CHECK(scale_center < 1.0, "OMNI-090 large gradient clipped at center");
    CHECK_NEAR(scale_boundary, 1.0, 1e-12,
               "OMNI-090 boundary conformal scaling avoids over-clipping");
    CHECK(scale_boundary > scale_center,
          "OMNI-090 per-modality conformal clip differs");

    double grad[2] = {20.0, 0.0};
    double riem_norm = wubu_reason_conformal_clip(1.0, center, 2, 4.0, grad, 2);
    CHECK_NEAR(riem_norm, 4.0, 1e-9, "OMNI-090 clipped Riemannian norm");
    CHECK_NEAR(grad[0] / lambda_center, 4.0, 1e-9,
               "OMNI-090 clipped vector matches threshold");

    double tiny[2] = {0.5, 0.0};
    double unchanged = wubu_reason_conformal_clip(1.0, center, 2, 4.0, tiny, 2);
    CHECK(unchanged < 4.0 && tiny[0] == 0.5,
          "OMNI-090 small gradient untouched");

    printf("[metric] OMNI-090 lambda=(%.4f,%.4f) scales=(%.4f,%.4f) riem=%.4f\n",
           lambda_center, lambda_boundary, scale_center, scale_boundary,
           riem_norm);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-091: binary Omni frame protocol
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_091(void)
{
    WuBuReasonFrameHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.item_id = UINT64_C(0x1234567890ABCDEF);
    hdr.modality = WUBU_REASON_MOD_IMAGE;
    hdr.flags = 3;
    hdr.payload_len = 10;
    hdr.token_count = 196;

    const uint8_t payload[10] = "hello omni";
    uint8_t frame[64];
    size_t n = wubu_reason_frame_encode(&hdr, payload, frame, sizeof(frame));
    CHECK(n == WUBU_REASON_FRAME_HEADER_BYTES + 10,
          "OMNI-091 frame total size");
    CHECK(wubu_reason_frame_encode(&hdr, payload, frame,
                                   WUBU_REASON_FRAME_HEADER_BYTES + 9) == 0,
          "OMNI-091 encode rejects undersized buffer");

    WuBuReasonFrameHeader out;
    const uint8_t *out_payload = NULL;
    CHECK(wubu_reason_frame_decode(frame, n, &out, &out_payload) == 0,
          "OMNI-091 frame decode succeeds");
    CHECK(out.item_id == hdr.item_id &&
          out.modality == hdr.modality &&
          out.flags == hdr.flags &&
          out.payload_len == hdr.payload_len &&
          out.token_count == hdr.token_count,
          "OMNI-091 header roundtrip");
    CHECK(memcmp(out_payload, payload, 10) == 0, "OMNI-091 payload roundtrip");
    CHECK(out.crc32c != 0, "OMNI-091 CRC stored");

    frame[WUBU_REASON_FRAME_HEADER_BYTES + 2] ^= 0x01u;
    CHECK(wubu_reason_frame_decode(frame, n, &out, &out_payload) == -1,
          "OMNI-091 payload corruption rejected");
    frame[WUBU_REASON_FRAME_HEADER_BYTES + 2] ^= 0x01u;
    CHECK(wubu_reason_frame_decode(frame, n - 1, &out, &out_payload) == -1,
          "OMNI-091 truncated frame rejected");
    frame[0] ^= 0xFFu;
    CHECK(wubu_reason_frame_decode(frame, n, &out, &out_payload) == -1,
          "OMNI-091 bad magic rejected");

    printf("[metric] OMNI-091 frame_bytes=%zu crc=0x%08x\n", n, out.crc32c);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-092: PCM16 -> WuBuZephyr tile pipeline
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_092(void)
{
    uint8_t pcm_bytes[6] = {0, 0, 0, 0, 0, 0};
    put_le16(pcm_bytes + 0, 0x03E8u); /* 1000    */
    put_le16(pcm_bytes + 2, 0xFC18u); /* -1000   */
    put_le16(pcm_bytes + 4, 0x7FFFu); /* 32767   */
    double decoded[3];
    int samples = wubu_reason_pcm16_decode(pcm_bytes, 6, decoded, 3);
    CHECK(samples == 3, "OMNI-092 PCM16 sample count");
    CHECK_NEAR(decoded[0], 1000.0 / 32768.0, 1e-12, "OMNI-092 PCM16 positive");
    CHECK_NEAR(decoded[1], -1000.0 / 32768.0, 1e-12,
               "OMNI-092 PCM16 negative");
    CHECK(decoded[2] > 0.999, "OMNI-092 PCM16 full scale");
    CHECK(wubu_reason_pcm16_decode(pcm_bytes, 6, decoded, 2) == -1,
          "OMNI-092 PCM16 decode capacity check");

    WuBuReasonZephyrCfg cfg;
    wubu_reason_zephyr_default_cfg(&cfg);
    cfg.tile_cols = 8;
    cfg.frames_per_col = 32;
    const size_t n = (size_t)cfg.tile_cols * cfg.frames_per_col;
    double *sine = (double *)malloc(n * sizeof(double));
    CHECK(sine != NULL, "OMNI-092 sine allocation");
    if (sine != NULL) {
        for (size_t i = 0; i < n; i++) {
            sine[i] = 0.5 * sin(2.0 * 3.14159265358979323846 * 500.0 *
                                (double)i / 16000.0);
        }
        double tile[8 * 3];
        CHECK(wubu_reason_zephyr_encode_tile(sine, n, &cfg, tile) == 0,
              "OMNI-092 tile encode succeeds");
        int bounded = 1;
        for (int i = 0; i < 8 * 3; i++) {
            if (tile[i] < 0.0 || tile[i] > 1.0) {
                bounded = 0;
            }
        }
        CHECK(bounded, "OMNI-092 tile cells in [0,1]");
        CHECK(tile[0] > 0.5 && tile[1] < 0.5, "OMNI-092 R/G capture peaks");
        CHECK_NEAR(tile[2], 0.35355339, 1e-4, "OMNI-092 B captures RMS");
        double fidelity = wubu_reason_zephyr_tile_fidelity_db(sine, n, &cfg);
        CHECK(fidelity >= cfg.sr_target_db,
              "OMNI-092 tile fidelity meets target dB");
        CHECK(wubu_reason_zephyr_encode_tile(sine, n - 1, &cfg, tile) == -1,
              "OMNI-092 tile rejects short input");
        printf("[metric] OMNI-092 fidelity_db=%.2f tile0=(%.3f,%.3f,%.3f)\n",
               fidelity, tile[0], tile[1], tile[2]);
        free(sine);
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-093: pure-C11 media decoders
 * ═══════════════════════════════════════════════════════════════════════════ */

static size_t build_png_chunk(uint8_t *dst, const char *type,
                              const uint8_t *data, uint32_t len)
{
    put_be32(dst, len);
    memcpy(dst + 4, type, 4);
    if (len > 0) {
        memcpy(dst + 8, data, len);
    }
    put_be32(dst + 8 + len, 0);
    return 12u + len;
}

static void test_omni_093(void)
{
    /* PPM P6 */
    const char *p6 = "P6\n2 2\n255\n";
    size_t p6_len = strlen(p6);
    uint8_t p6_data[64];
    memcpy(p6_data, p6, p6_len);
    const uint8_t p6_pixels[12] = {255, 0, 0, 0, 255, 0,
                                   0, 0, 255, 255, 255, 255};
    memcpy(p6_data + p6_len, p6_pixels, 12);
    WuBuReasonImage img;
    CHECK(wubu_reason_ppm_decode(p6_data, p6_len + 12, &img) == 0,
          "OMNI-093 PPM P6 decode");
    CHECK(img.width == 2 && img.height == 2 && img.channels == 3,
          "OMNI-093 PPM P6 dimensions");
    CHECK(img.pixels != NULL && img.pixels[0] == 255 && img.pixels[4] == 255,
          "OMNI-093 PPM P6 pixel values");
    wubu_reason_image_free(&img);
    CHECK(img.pixels == NULL, "OMNI-093 image free clears pixels");

    /* PPM P3 ascii */
    const char *p3 = "P3\n# comment\n2 1\n255\n255 0 0 0 255 0\n";
    CHECK(wubu_reason_ppm_decode((const uint8_t *)p3, strlen(p3), &img) == 0,
          "OMNI-093 PPM P3 decode");
    CHECK(img.width == 2 && img.height == 1 && img.pixels[3] == 0 &&
          img.pixels[4] == 255, "OMNI-093 PPM P3 pixel values");
    wubu_reason_image_free(&img);

    /* BMP 24-bit, bottom-up, padded rows */
    uint8_t bmp[54 + 16];
    memset(bmp, 0, sizeof(bmp));
    bmp[0] = 'B';
    bmp[1] = 'M';
    put_le32(bmp + 10, 54);
    put_le32(bmp + 14, 40);
    put_le32(bmp + 18, 2);
    put_le32(bmp + 22, 2);
    put_le16(bmp + 26, 1);
    put_le16(bmp + 28, 24);
    put_le32(bmp + 30, 0);
    /* bottom row: C=(0,0,255) then D=(255,255,255) */
    bmp[54 + 0] = 255; bmp[54 + 1] = 0;   bmp[54 + 2] = 0;
    bmp[54 + 3] = 255; bmp[54 + 4] = 255; bmp[54 + 5] = 255;
    /* top row: A=(255,0,0) then B=(0,255,0) */
    bmp[54 + 8 + 0] = 0;   bmp[54 + 8 + 1] = 0;   bmp[54 + 8 + 2] = 255;
    bmp[54 + 8 + 3] = 0;   bmp[54 + 8 + 4] = 255; bmp[54 + 8 + 5] = 0;
    CHECK(wubu_reason_bmp_decode(bmp, sizeof(bmp), &img) == 0,
          "OMNI-093 BMP decode");
    CHECK(img.width == 2 && img.height == 2 && img.channels == 3,
          "OMNI-093 BMP dimensions");
    CHECK(img.pixels[0] == 255 && img.pixels[1] == 0 && img.pixels[2] == 0 &&
          img.pixels[3] == 0 && img.pixels[4] == 255 && img.pixels[5] == 0,
          "OMNI-093 BMP top row RGB");
    CHECK(img.pixels[6] == 0 && img.pixels[7] == 0 && img.pixels[8] == 255 &&
          img.pixels[9] == 255 && img.pixels[10] == 255 && img.pixels[11] == 255,
          "OMNI-093 BMP bottom row RGB");
    wubu_reason_image_free(&img);

    /* PNG 2x2 RGB with stored deflate blocks */
    uint8_t png[256];
    size_t pos = 0;
    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    memcpy(png + pos, sig, 8);
    pos += 8;
    uint8_t ihdr[13];
    memset(ihdr, 0, sizeof(ihdr));
    put_be32(ihdr + 0, 2);
    put_be32(ihdr + 4, 2);
    ihdr[8] = 8;  /* depth */
    ihdr[9] = 2;  /* RGB */
    pos += build_png_chunk(png + pos, "IHDR", ihdr, 13);

    uint8_t raw[14];
    raw[0] = 0;
    raw[1] = 255; raw[2] = 0; raw[3] = 0;
    raw[4] = 0; raw[5] = 255; raw[6] = 0;
    raw[7] = 2; /* Up filter */
    raw[8] = 0; raw[9] = 0; raw[10] = 0;
    raw[11] = 0; raw[12] = 0; raw[13] = 0;

    uint8_t idat[32];
    size_t zpos = 0;
    idat[zpos++] = 0x78;
    idat[zpos++] = 0x01;
    idat[zpos++] = 0x01; /* final stored block */
    put_le16(idat + zpos, 14);
    zpos += 2;
    put_le16(idat + zpos, (uint16_t)~14u);
    zpos += 2;
    memcpy(idat + zpos, raw, 14);
    zpos += 14;
    pos += build_png_chunk(png + pos, "IDAT", idat, (uint32_t)zpos);
    pos += build_png_chunk(png + pos, "IEND", NULL, 0);

    CHECK(wubu_reason_png_decode(png, pos, &img) == 0,
          "OMNI-093 PNG stored-deflate decode");
    CHECK(img.width == 2 && img.height == 2 && img.channels == 3,
          "OMNI-093 PNG dimensions");
    CHECK(img.pixels[0] == 255 && img.pixels[1] == 0 && img.pixels[2] == 0 &&
          img.pixels[3] == 0 && img.pixels[4] == 255 && img.pixels[5] == 0 &&
          img.pixels[6] == 255 && img.pixels[7] == 0 && img.pixels[8] == 0 &&
          img.pixels[9] == 0 && img.pixels[10] == 255 && img.pixels[11] == 0,
          "OMNI-093 PNG scanline filter reconstruction");
    wubu_reason_image_free(&img);
    CHECK(wubu_reason_png_has_iend(png, pos) == 1,
          "OMNI-093 PNG IEND present");
    CHECK(wubu_reason_png_has_iend(png, pos - 12) == 0,
          "OMNI-093 PNG missing IEND detected");

    /* WAV PCM16 mono */
    uint8_t wav[44 + 4];
    memset(wav, 0, sizeof(wav));
    memcpy(wav, "RIFF", 4);
    put_le32(wav + 4, 40);
    memcpy(wav + 8, "WAVE", 4);
    memcpy(wav + 12, "fmt ", 4);
    put_le32(wav + 16, 16);
    put_le16(wav + 20, 1);
    put_le16(wav + 22, 1);
    put_le32(wav + 24, 8000);
    put_le32(wav + 28, 16000);
    put_le16(wav + 32, 2);
    put_le16(wav + 34, 16);
    memcpy(wav + 36, "data", 4);
    put_le32(wav + 40, 4);
    put_le16(wav + 44, 1000);
    put_le16(wav + 46, 0xFC18u);
    WuBuReasonAudio audio;
    CHECK(wubu_reason_wav_decode(wav, sizeof(wav), &audio) == 0,
          "OMNI-093 WAV decode");
    CHECK(audio.sample_rate == 8000 && audio.channels == 1 &&
          audio.bits_per_sample == 16 && audio.n_frames == 2,
          "OMNI-093 WAV metadata");
    CHECK_NEAR(audio.samples[0], 1000.0 / 32768.0, 1e-12,
               "OMNI-093 WAV sample 0");
    CHECK_NEAR(audio.samples[1], -1000.0 / 32768.0, 1e-12,
               "OMNI-093 WAV sample 1");
    wubu_reason_audio_free(&audio);

    /* JPEG SOF probe */
    uint8_t jpeg[32];
    memset(jpeg, 0, sizeof(jpeg));
    size_t jp = 0;
    jpeg[jp++] = 0xFF; jpeg[jp++] = 0xD8;
    jpeg[jp++] = 0xFF; jpeg[jp++] = 0xE0;
    put_be16(jpeg + jp, 16); jp += 2;
    memset(jpeg + jp, 0, 14); jp += 14;
    jpeg[jp++] = 0xFF; jpeg[jp++] = 0xC0;
    put_be16(jpeg + jp, 8); jp += 2;
    jpeg[jp++] = 8;
    put_be16(jpeg + jp, 1080); jp += 2;
    put_be16(jpeg + jp, 1920); jp += 2;
    jpeg[jp++] = 1;
    uint32_t jw = 0, jh = 0;
    CHECK(wubu_reason_jpeg_probe(jpeg, jp, &jw, &jh) == 0,
          "OMNI-093 JPEG probe succeeds");
    CHECK(jw == 1920 && jh == 1080, "OMNI-093 JPEG SOF dimensions");

    printf("[metric] OMNI-093 ppm/bmp/png/wav/jpeg=%.0fx%.0f\n",
           (double)jw, (double)jh);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-094: hierarchical temporal slices
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_094(void)
{
    enum { N_FRAMES = 1000 };
    uint64_t stamps[N_FRAMES];
    uint32_t payload[N_FRAMES];
    uint32_t order[N_FRAMES];
    for (int i = 0; i < N_FRAMES; i++) {
        stamps[i] = (uint64_t)i * UINT64_C(10000000); /* 10 ms */
        payload[i] = 5000u + (uint32_t)i;
    }
    const uint64_t durations[4] = {UINT64_C(10000000),
                                   UINT64_C(100000000),
                                   UINT64_C(1000000000),
                                   UINT64_C(10000000000)};
    WuBuReasonTemporalSlice slices[2000];
    uint32_t n_slices = 0;
    int total = wubu_reason_temporal_hierarchy(stamps, payload, N_FRAMES,
                                               durations, 4, slices, 2000,
                                               &n_slices, order);
    CHECK(total == 1111, "OMNI-094 total nested slices = 1000+100+10+1");
    CHECK(n_slices == 1111, "OMNI-094 slice count output");
    CHECK(order[0] == payload[0] && order[999] == payload[999],
          "OMNI-094 payload order preserved");

    uint32_t level_counts[4] = {0, 0, 0, 0};
    for (uint32_t i = 0; i < n_slices; i++) {
        level_counts[slices[i].level]++;
    }
    CHECK(level_counts[0] == 1000 && level_counts[1] == 100 &&
          level_counts[2] == 10 && level_counts[3] == 1,
          "OMNI-094 hierarchical level cardinalities");
    CHECK(slices[1000].frame_count == 10,
          "OMNI-094 100ms slice aggregates ten frames");
    CHECK(slices[1100].frame_count == 100,
          "OMNI-094 1s slice aggregates 100 frames");
    CHECK(slices[1110].frame_count == 1000,
          "OMNI-094 10s slice aggregates 1000 frames");
    CHECK(slices[0].parent_index == 1000,
          "OMNI-094 finest slice parent links to coarser slice");
    CHECK(slices[1000].parent_index == 1100,
          "OMNI-094 middle slice parent links upward");
    CHECK(slices[1110].parent_index == UINT32_MAX,
          "OMNI-094 coarsest slice has no parent");
    CHECK(slices[0].start_ns == 0 && slices[0].end_ns == 10000000,
          "OMNI-094 slice time bounds");

    uint32_t small_n = 0;
    CHECK(wubu_reason_temporal_hierarchy(stamps, payload, N_FRAMES,
                                         durations, 4, slices, 10,
                                         &small_n, order) == -2,
          "OMNI-094 insufficient slice capacity detected");
    uint64_t unsorted[2] = {20, 10};
    uint32_t ids[2] = {1, 2};
    uint32_t o2[2];
    WuBuReasonTemporalSlice s2[4];
    CHECK(wubu_reason_temporal_hierarchy(unsorted, ids, 2, durations, 2,
                                         s2, 4, &small_n, o2) == -1,
          "OMNI-094 unsorted timestamps rejected");

    printf("[metric] OMNI-094 slices=%d levels=(%u,%u,%u,%u)\n",
           total, level_counts[0], level_counts[1], level_counts[2],
           level_counts[3]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-095: Best-Fit-Decreasing Omni sequence packer
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_095(void)
{
    const WuBuReasonPackItem items[6] = {
        {0, WUBU_REASON_MOD_TEXT, 6},
        {1, WUBU_REASON_MOD_IMAGE, 5},
        {2, WUBU_REASON_MOD_TEXT, 4},
        {3, WUBU_REASON_MOD_AUDIO, 3},
        {4, WUBU_REASON_MOD_TEXT, 2},
        {5, WUBU_REASON_MOD_ZEPHYR, 1}
    };
    WuBuReasonPackSlot slots[6];
    WuBuReasonPackResult res;
    CHECK(wubu_reason_pack_bfd(items, 6, 10, slots, 6, &res) == 0,
          "OMNI-095 BFD pack succeeds");
    CHECK(res.n_sequences == 3, "OMNI-095 three sequences created");
    CHECK(res.total_tokens == 21, "OMNI-095 total tokens preserved");
    CHECK(res.total_padding == 9, "OMNI-095 padding computed");
    CHECK_NEAR(res.fill_ratio, 21.0 / 30.0, 1e-12,
               "OMNI-095 fill ratio");

    uint32_t seen[6] = {0, 0, 0, 0, 0, 0};
    uint32_t bin_sum[3] = {0, 0, 0};
    uint32_t next_off[3] = {0, 0, 0};
    int boundaries_ok = 1;
    for (int i = 0; i < 6; i++) {
        uint32_t seq = slots[i].sequence_index;
        if (seq >= 3) {
            boundaries_ok = 0;
            continue;
        }
        if (slots[i].offset != next_off[seq]) {
            boundaries_ok = 0;
        }
        next_off[seq] += slots[i].tokens;
        bin_sum[seq] += slots[i].tokens;
        if (slots[i].item_id < 6) {
            seen[slots[i].item_id]++;
        }
    }
    CHECK(boundaries_ok, "OMNI-095 item boundaries contiguous");
    int all_seen = 1;
    for (int i = 0; i < 6; i++) {
        if (seen[i] != 1) {
            all_seen = 0;
        }
    }
    CHECK(all_seen, "OMNI-095 every item packed exactly once");
    int cap_ok = 1;
    for (int s = 0; s < 3; s++) {
        if (bin_sum[s] > 10) {
            cap_ok = 0;
        }
    }
    CHECK(cap_ok, "OMNI-095 sequence budgets respected");
    CHECK(bin_sum[0] == 10 && bin_sum[1] == 10 && bin_sum[2] == 1,
          "OMNI-095 best-fit bin occupancy");
    printf("[metric] OMNI-095 seqs=%u fill=%.4f padding=%u\n",
           res.n_sequences, res.fill_ratio, res.total_padding);

    const WuBuReasonPackItem too_big[1] = {{0, WUBU_REASON_MOD_TEXT, 11}};
    CHECK(wubu_reason_pack_bfd(too_big, 1, 10, slots, 6, &res) == -1,
          "OMNI-095 item larger than budget rejected");
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-096: pHash, acoustic fingerprint, dedup index
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_096(void)
{
    enum { W = 64, H = 64 };
    double *gray = (double *)malloc((size_t)W * H * sizeof(double));
    double *noisy = (double *)malloc((size_t)W * H * sizeof(double));
    double *inverted = (double *)malloc((size_t)W * H * sizeof(double));
    CHECK(gray != NULL && noisy != NULL && inverted != NULL,
          "OMNI-096 image buffers allocated");
    if (gray != NULL && noisy != NULL && inverted != NULL) {
        for (uint32_t y = 0; y < H; y++) {
            for (uint32_t x = 0; x < W; x++) {
                size_t i = (size_t)y * W + x;
                double v = (x < 32) ? ((y < 32) ? 0.2 : 0.8)
                                    : ((y < 32) ? 0.7 : 0.3);
                gray[i] = v;
                noisy[i] = v + 0.01 * ((x + y) % 2 == 0 ? 1.0 : -1.0);
                inverted[i] = 1.0 - v;
            }
        }
        uint64_t h0 = wubu_reason_phash(gray, W, H);
        uint64_t h1 = wubu_reason_phash(noisy, W, H);
        uint64_t h2 = wubu_reason_phash(inverted, W, H);
        uint32_t d_noisy = wubu_reason_phash_distance(h0, h1);
        uint32_t d_inv = wubu_reason_phash_distance(h0, h2);
        CHECK(wubu_reason_phash_distance(h0, h0) == 0,
              "OMNI-096 identical image hashes equal");
        CHECK(d_noisy <= 8, "OMNI-096 near-duplicate image hashes close");
        CHECK(d_inv > d_noisy, "OMNI-096 inverted image hashes far");
        CHECK(h0 != 0 || h1 != 0, "OMNI-096 pHash is populated");

        printf("[metric] OMNI-096 phash d_noisy=%u d_inv=%u\n", d_noisy, d_inv);
    }
    free(gray);
    free(noisy);
    free(inverted);

    enum { NPCM = 4096 };
    double *pcm_a = (double *)malloc(NPCM * sizeof(double));
    double *pcm_b = (double *)malloc(NPCM * sizeof(double));
    CHECK(pcm_a != NULL && pcm_b != NULL, "OMNI-096 pcm buffers allocated");
    if (pcm_a != NULL && pcm_b != NULL) {
        for (int i = 0; i < NPCM; i++) {
            pcm_a[i] = 0.5 * sin(2.0 * 3.14159265358979323846 * 440.0 *
                                 (double)i / 16000.0);
            pcm_b[i] = 0.5 * sin(2.0 * 3.14159265358979323846 * 880.0 *
                                 (double)i / 16000.0);
        }
        const double bands[4] = {300.0, 440.0, 880.0, 1500.0};
        uint64_t fa = wubu_reason_acoustic_fingerprint(pcm_a, NPCM, 16000,
                                                       bands, 4, 16);
        uint64_t fa2 = wubu_reason_acoustic_fingerprint(pcm_a, NPCM, 16000,
                                                        bands, 4, 16);
        uint64_t fb = wubu_reason_acoustic_fingerprint(pcm_b, NPCM, 16000,
                                                       bands, 4, 16);
        CHECK(fa == fa2, "OMNI-096 acoustic fingerprint deterministic");
        CHECK(wubu_reason_phash_distance(fa, fb) > 0,
              "OMNI-096 different tones fingerprint differently");

        WuBuReasonDedupIndex idx;
        CHECK(wubu_reason_dedup_init(&idx, 16, 3) == 0,
              "OMNI-096 dedup init");
        CHECK(wubu_reason_dedup_text(&idx, WUBU_REASON_MOD_TEXT, 1234) == 0,
              "OMNI-096 first text hash accepted");
        CHECK(wubu_reason_dedup_text(&idx, WUBU_REASON_MOD_TEXT, 1234) == 1,
              "OMNI-096 duplicate text hash rejected");
        CHECK(wubu_reason_dedup_text(&idx, WUBU_REASON_MOD_TEXT, 5678) == 0,
              "OMNI-096 distinct text hash accepted");
        CHECK(wubu_reason_dedup_phash(&idx, WUBU_REASON_MOD_IMAGE, fa, 4) == 0,
              "OMNI-096 first image hash accepted");
        CHECK(wubu_reason_dedup_phash(&idx, WUBU_REASON_MOD_IMAGE, fa, 4) == 1,
              "OMNI-096 exact image duplicate rejected");
        CHECK(wubu_reason_dedup_phash(&idx, WUBU_REASON_MOD_IMAGE,
                                      fa ^ UINT64_C(1), 4) == 1,
              "OMNI-096 near image duplicate rejected");
        CHECK(wubu_reason_dedup_phash(&idx, WUBU_REASON_MOD_IMAGE, fb, 4) == 0,
              "OMNI-096 far image hash accepted");
        wubu_reason_dedup_free(&idx);
        printf("[metric] OMNI-096 acoustic_dist=%u\n",
               wubu_reason_phash_distance(fa, fb));
    }
    free(pcm_a);
    free(pcm_b);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-097: media hygiene filter
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_097(void)
{
    WuBuReasonHygieneCfg cfg;
    wubu_reason_hygiene_default_cfg(&cfg);

    enum { W = 64, H = 64 };
    double *gray = (double *)malloc((size_t)W * H * sizeof(double));
    CHECK(gray != NULL, "OMNI-097 image buffer allocated");
    if (gray != NULL) {
        for (uint32_t y = 0; y < H; y++) {
            for (uint32_t x = 0; x < W; x++) {
                gray[(size_t)y * W + x] = ((x * 7u + y * 13u) % 17u) / 17.0;
            }
        }
        CHECK(wubu_reason_image_hygiene(gray, W, H, &cfg),
              "OMNI-097 patterned image accepted");
        for (size_t i = 0; i < (size_t)W * H; i++) {
            gray[i] = 0.5;
        }
        CHECK(!wubu_reason_image_hygiene(gray, W, H, &cfg),
              "OMNI-097 solid blank frame rejected");
        gray[0] = NAN;
        CHECK(!wubu_reason_image_hygiene(gray, W, H, &cfg),
              "OMNI-097 non-finite pixel rejected");
        gray[0] = 0.0;
        CHECK(!wubu_reason_image_hygiene(gray, 1, 5000, &cfg),
              "OMNI-097 tiny width rejected");
        CHECK(!wubu_reason_image_hygiene(gray, 32, 300, &cfg),
              "OMNI-097 extreme aspect ratio rejected");
        free(gray);
    }

    enum { N = 1024 };
    double pcm[N];
    for (int i = 0; i < N; i++) {
        pcm[i] = 0.5 * sin(2.0 * 3.14159265358979323846 * 440.0 *
                           (double)i / 16000.0);
    }
    CHECK(wubu_reason_audio_hygiene(pcm, N, &cfg),
          "OMNI-097 clean sine audio accepted");
    for (int i = 0; i < N; i++) {
        pcm[i] = 0.0;
    }
    CHECK(!wubu_reason_audio_hygiene(pcm, N, &cfg),
          "OMNI-097 silent audio rejected");
    for (int i = 0; i < N; i++) {
        pcm[i] = (i % 2 == 0) ? 1.0 : -1.0;
    }
    CHECK(!wubu_reason_audio_hygiene(pcm, N, &cfg),
          "OMNI-097 clipped audio rejected");
    for (int i = 0; i < N; i++) {
        pcm[i] = 0.5;
    }
    CHECK(!wubu_reason_audio_hygiene(pcm, N, &cfg),
          "OMNI-097 DC-offset audio rejected");
    pcm[0] = NAN;
    CHECK(!wubu_reason_audio_hygiene(pcm, N, &cfg),
          "OMNI-097 non-finite audio rejected");

    const uint8_t short_bytes[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint8_t good_bytes[32];
    memset(good_bytes, 0, sizeof(good_bytes));
    CHECK(!wubu_reason_container_hygiene(short_bytes, sizeof(short_bytes), &cfg),
          "OMNI-097 truncated container rejected");
    CHECK(wubu_reason_container_hygiene(good_bytes, sizeof(good_bytes), &cfg),
          "OMNI-097 sufficient container accepted");

    printf("[metric] OMNI-097 image/audio/container hygiene gates exercised\n");
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-098: token-budgeted DRR scheduler
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_098(void)
{
    const double quanta[3] = {100.0, 100.0, 100.0};
    const double cost[3] = {1.0, 50.0, 20.0};
    WuBuReasonDrr st;
    CHECK(wubu_reason_drr_init(&st, 3, quanta, cost) == 0,
          "OMNI-098 DRR init");
    double served_tokens[3] = {0.0, 0.0, 0.0};
    uint32_t served_items[3] = {0, 0, 0};
    int rc = 0;
    for (int call = 0; call < 428; call++) {
        uint32_t mod = 0;
        double tok = 0.0;
        rc = wubu_reason_drr_next(&st, &mod, &tok);
        if (rc != 0) {
            break;
        }
        if (mod >= 3) {
            rc = -1;
            break;
        }
        served_tokens[mod] += tok;
        served_items[mod]++;
    }
    CHECK(rc == 0, "OMNI-098 DRR serves steadily");
    CHECK_NEAR(served_tokens[0], served_tokens[1], 1e-9,
               "OMNI-098 equal token fairness text vs image");
    CHECK_NEAR(served_tokens[1], served_tokens[2], 1e-9,
               "OMNI-098 equal token fairness image vs audio");
    CHECK(served_items[0] > served_items[1] && served_items[1] < served_items[2],
          "OMNI-098 expensive modalities dispatched less often");
    CHECK_NEAR(served_items[0] / (double)served_tokens[0], 1.0, 1e-12,
               "OMNI-098 text cost accounting");

    const double bad_quanta[2] = {1.0, 0.0};
    const double bad_cost[2] = {1.0, 1.0};
    CHECK(wubu_reason_drr_init(&st, 2, bad_quanta, bad_cost) == -1,
          "OMNI-098 invalid quantum rejected");

    WuBuReasonDrr default_st;
    wubu_reason_drr_default_cfg(&default_st, 2);
    CHECK_NEAR(default_st.quantum[0], 1.0, 1e-12,
               "OMNI-098 default quantum");
    CHECK_NEAR(default_st.token_cost[0], 1.0, 1e-12,
               "OMNI-098 default token cost");
    uint32_t first_mod = 0;
    double first_cost = 0.0;
    CHECK(wubu_reason_drr_next(&default_st, &first_mod, &first_cost) == 0 &&
          first_mod == 0, "OMNI-098 default scheduler starts at text");

    printf("[metric] OMNI-098 items=(%u,%u,%u) tokens=(%.0f,%.0f,%.0f)\n",
           served_items[0], served_items[1], served_items[2],
           served_tokens[0], served_tokens[1], served_tokens[2]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Modality names + entry point
 * ═══════════════════════════════════════════════════════════════════════════ */

/* ═══════════════════════════════════════════════════════════════════════════
 * Deterministic synthetic reasoning-policy accuracy audit
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_reason_accuracy_and_finiteness(void)
{
    WuBuReasonMuonCfg mcfg;
    wubu_reason_muon_default_cfg(&mcfg);
    uint32_t route_total = 0u;
    uint32_t route_correct = 0u;
    int route_finite = 1;

    for (uint32_t i = 0; i < 128u; i++) {
        WuBuReasonTensorSpec spec;
        memset(&spec, 0, sizeof(spec));
        WuBuReasonMuonRoute expected = WUBU_REASON_ROUTE_ADAMW;
        switch (i % 8u) {
        case 0u:
            spec.rank = 1u;
            spec.dims[0] = 512u;
            expected = WUBU_REASON_ROUTE_ADAMW;
            break;
        case 1u:
            spec.rank = 2u;
            spec.dims[0] = 8u;
            spec.dims[1] = 8u;
            expected = WUBU_REASON_ROUTE_ADAMW;
            break;
        case 2u:
            spec.rank = 2u;
            spec.dims[0] = 32u;
            spec.dims[1] = 16u;
            expected = WUBU_REASON_ROUTE_MUON_MATRIX;
            break;
        case 3u:
            spec.rank = 2u;
            spec.dims[0] = 32u;
            spec.dims[1] = 16u;
            spec.is_modality_head = true;
            expected = WUBU_REASON_ROUTE_MUON_HEAD;
            break;
        case 4u:
            spec.rank = 3u;
            spec.dims[0] = 32u;
            spec.dims[1] = 16u;
            spec.dims[2] = 3u;
            expected = WUBU_REASON_ROUTE_MUON_CONV;
            break;
        case 5u:
            spec.rank = 4u;
            spec.dims[0] = 32u;
            spec.dims[1] = 16u;
            spec.dims[2] = 3u;
            spec.dims[3] = 3u;
            expected = WUBU_REASON_ROUTE_MUON_CONV;
            break;
        case 6u:
            spec.rank = 4u;
            spec.dims[0] = 32u;
            spec.dims[1] = 16u;
            spec.dims[2] = 3u;
            spec.dims[3] = 3u;
            spec.is_modality_head = true;
            expected = WUBU_REASON_ROUTE_MUON_HEAD;
            break;
        default:
            spec.rank = 5u;
            spec.dims[0] = 32u;
            spec.dims[1] = 16u;
            spec.dims[2] = 3u;
            spec.dims[3] = 3u;
            expected = WUBU_REASON_ROUTE_ADAMW;
            break;
        }
        WuBuReasonMuonRoute got = wubu_reason_muon_route(&spec, &mcfg);
        if (got < WUBU_REASON_ROUTE_ADAMW ||
            got > WUBU_REASON_ROUTE_MUON_HEAD) {
            route_finite = 0;
        }
        route_total++;
        if (got == expected) route_correct++;
    }
    CHECK(route_finite, "reason audit routing labels valid");
    double route_acc = (double)route_correct / (double)route_total;
    CHECK(route_acc >= 0.95,
          "reason audit Muon routing accuracy >= 95%");

    WuBuReasonDedupIndex dedup;
    CHECK(wubu_reason_dedup_init(&dedup, 128u, 2u) == 0,
          "reason audit dedup index init");
    uint32_t dedup_total = 0u;
    uint32_t dedup_correct = 0u;
    uint64_t rng = 0xDEADBEEF12345678ULL;
    for (uint32_t i = 0; i < 64u; i++) {
        uint64_t h = wubu_reason_rng_next(&rng);
        uint32_t modality = i & 1u;
        int first = wubu_reason_dedup_text(&dedup, modality, h);
        int second = wubu_reason_dedup_text(&dedup, modality, h);
        dedup_total += 2u;
        if (first == 0) dedup_correct++;
        if (second == 1) dedup_correct++;
    }
    wubu_reason_dedup_free(&dedup);
    double dedup_acc = (double)dedup_correct / (double)dedup_total;
    CHECK(dedup_acc >= 0.95,
          "reason audit duplicate detection accuracy >= 95%");

    WuBuReasonCurriculumCfg ccfg;
    wubu_reason_curriculum_default_cfg(&ccfg);
    uint32_t curric_total = 0u;
    uint32_t curric_correct = 0u;
    for (uint32_t i = 0; i < 101u; i++) {
        double progress = (double)i / 101.0;
        uint32_t expected = 0u;
        while (expected + 1u < WUBU_REASON_MAX_STAGES &&
               progress >= ccfg.stage_end[expected]) {
            expected++;
        }
        uint32_t got = wubu_reason_curriculum_stage(progress, &ccfg);
        curric_total++;
        if (got == expected) curric_correct++;
    }
    double curric_acc = (double)curric_correct / (double)curric_total;
    CHECK(curric_acc >= 0.95,
          "reason audit curriculum-stage accuracy >= 95%");

    double total = (double)(route_total + dedup_total + curric_total);
    double correct = (double)(route_correct + dedup_correct + curric_correct);
    double accuracy = correct / total;
    CHECK(isfinite(accuracy) && accuracy >= 0.95,
          "reason audit combined synthetic accuracy >= 95%");
    printf("[metric] reason_audit route_acc=%.4f dedup_acc=%.4f "
           "curric_acc=%.4f accuracy=%.4f\n",
           route_acc, dedup_acc, curric_acc, accuracy);
}

static void test_modality_names(void)
{
    static const char *expected[6] = {"text", "image", "zephyr",
                                      "audio", "video", "action"};
    for (uint32_t m = 0; m < 6; m++) {
        CHECK(strcmp(wubu_reason_modality_name((WuBuReasonModality)m),
                     expected[m]) == 0,
              "OMNI-099 modality name");
    }
    CHECK(strcmp(wubu_reason_modality_name((WuBuReasonModality)99),
                 "unknown") == 0,
          "OMNI-099 unknown modality name");
}

static void r_put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static void r_put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void test_reason_safety_regressions(void)
{
    /* Zero-length IDAT must be rejected without calling memcpy(NULL, ...). */
    uint8_t png[8 + 25 + 12 + 12];
    memset(png, 0, sizeof(png));
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    memcpy(png, sig, 8);
    size_t p = 8;
    r_put_be32(png + p, 13); memcpy(png + p + 4, "IHDR", 4);
    r_put_be32(png + p + 8, 1); r_put_be32(png + p + 12, 1);
    png[p + 16] = 8; png[p + 17] = 2; png[p + 20] = 0;
    p += 25;
    r_put_be32(png + p, 0); memcpy(png + p + 4, "IDAT", 4);
    p += 12;
    r_put_be32(png + p, 0); memcpy(png + p + 4, "IEND", 4);
    p += 12;
    WuBuReasonImage img;
    CHECK(wubu_reason_png_decode(png, p, &img) == -1,
          "PNG zero-length IDAT rejected without NULL memcpy");

    const char *overflow_ppm = "P6\n4294967295 4294967295 255\n";
    CHECK(wubu_reason_ppm_decode((const uint8_t *)overflow_ppm,
                                 strlen(overflow_ppm), &img) == -1,
          "PPM rejects dimension product overflow");
    const char *digit_ppm = "P6\n999999999999 1 255\n";
    CHECK(wubu_reason_ppm_decode((const uint8_t *)digit_ppm,
                                 strlen(digit_ppm), &img) == -1,
          "PPM rejects uint32 integer overflow while parsing");

    uint8_t bmp[54];
    memset(bmp, 0, sizeof(bmp));
    bmp[0] = 'B'; bmp[1] = 'M';
    r_put_le32(bmp + 10, 54);
    r_put_le32(bmp + 18, 1);
    r_put_le32(bmp + 22, 0x80000000u); /* INT32_MIN height */
    bmp[28] = 24;
    CHECK(wubu_reason_bmp_decode(bmp, sizeof(bmp), &img) == -1,
          "BMP rejects INT32_MIN height without signed negation UB");

    double tiny_pcm[4] = {0.1, 0.2, 0.3, 0.4};
    double freqs[4] = {100.0, 200.0, 300.0, 400.0};
    CHECK(wubu_reason_acoustic_fingerprint(tiny_pcm, 4u, 16000u, freqs,
                                           0xFFFFFFFFu, 0xFFFFFFFFu) == 0u,
          "acoustic fingerprint rejects overflowing n_bands*n_frames");

    double nan_logits[4] = {0.0, NAN, 1.0, 2.0};
    WuBuReasonHeadCfg hcfg;
    wubu_reason_head_default_cfg(&hcfg);
    CHECK(wubu_reason_z_loss(nan_logits, 4u, &hcfg) == 0.0,
          "z_loss returns finite zero for NaN logits");

    double nan_angles[2] = {0.1, NAN};
    CHECK(isfinite(wubu_reason_circular_rbar(nan_angles, 2u)),
          "circular_rbar stays finite with NaN angle");

    WuBuReasonZephyrCfg zcfg;
    wubu_reason_zephyr_default_cfg(&zcfg);
    zcfg.tile_cols = 1u;
    zcfg.frames_per_col = 2u;
    zcfg.clip_limit = 0.5;
    double loud_pcm[2] = {1.0, 1.0};
    double tile[3] = {0.0, 0.0, 0.0};
    CHECK(wubu_reason_zephyr_encode_tile(loud_pcm, 2u, &zcfg, tile) == 0 &&
          tile[0] <= 0.5 && tile[1] <= 0.5 && tile[2] <= 0.5,
          "zephyr encoder respects clip_limit");

    WuBuReasonPackItem items[2] = {
        {1u, 0u, 0xFFFFFFFFu}, {2u, 0u, 0xFFFFFFFFu}};
    WuBuReasonPackSlot slots[2];
    WuBuReasonPackResult pres;
    CHECK(wubu_reason_pack_bfd(items, 2u, 0xFFFFFFFFu, slots, 2u, &pres) == -1,
          "pack_bfd rejects uint32 total token overflow");
}

int main(void)
{
    test_omni_079();
    test_omni_080();
    test_omni_081();
    test_omni_082();
    test_omni_083();
    test_omni_084();
    test_omni_085();
    test_omni_086();
    test_omni_087();
    test_omni_088();
    test_omni_089();
    test_omni_090();
    test_omni_091();
    test_omni_092();
    test_omni_093();
    test_omni_094();
    test_omni_095();
    test_omni_096();
    test_omni_097();
    test_omni_098();
    test_reason_accuracy_and_finiteness();
    test_modality_names();
    test_reason_safety_regressions();

    printf("[test_omni_reason] pass=%d fail=%d total=%d\n",
           g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}

/*
 * test_flex_train.c -- Hard numeric gates for MLA, MTP, GRPO RL and
 * CanvasGPT pages nested inside Poincare balls.
 */
#include "wubu_flex_train.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;
static int g_failed = 0;

static void check(int cond, const char *name) {
    g_checks++;
    if (cond) {
        printf("  [PASS] %s\n", name);
    } else {
        printf("  [FAIL] %s\n", name);
        g_failed++;
    }
}

static void fill_gaussian(double *x, size_t n, double std, uint64_t seed) {
    uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i) x[i] = std * wubu_flex_gaussian(&rng);
}

/* ==========================================================================
 * Gate 1: MLA on Poincare ball
 * ========================================================================== */

/* Genuine SVD compression gate: a full-rank random matrix must show real
 * rank-k truncation error, while a true rank-k matrix reconstructs exactly. */
static void test_mla_svd_lowrank(void) {
    printf("\n--- MLA genuine low-rank SVD compression check ---\n");
    const size_t m = 16, n = 8;
    double *mat = (double *)calloc(m * n, sizeof(double));
    double *approx = (double *)calloc(m * n, sizeof(double));
    double svals[8];
    if (!mat || !approx) {
        printf("  [FAIL] allocation\n");
        g_failed++;
        free(mat); free(approx);
        return;
    }
    fill_gaussian(mat, m * n, 1.0, 20261225u);
    double rel1 = 0.0, rel2 = 0.0, rel8 = 0.0;
    check(wubu_flex_svd_rank_k(mat, m, n, 1, approx, &rel1, svals) == 0,
          "SVD rank-1 on full-rank random matrix");
    check(wubu_flex_svd_rank_k(mat, m, n, 2, approx, &rel2, NULL) == 0,
          "SVD rank-2 on full-rank random matrix");
    check(wubu_flex_svd_rank_k(mat, m, n, 8, approx, &rel8, NULL) == 0,
          "SVD rank-8 on full-rank random matrix");
    printf("  random full-rank %zux%zu: sigma=[%.3f, %.3f, ..., %.3f], "
           "rank-1 err=%.4f, rank-2 err=%.4f, rank-8 err=%.2e\n",
           m, n, svals[0], svals[1], svals[7], rel1, rel2, rel8);
    check(svals[0] > 0.0 && svals[n - 1] > 0.0,
          "random matrix has full rank (all 8 singular values > 0)");
    check(rel1 > 0.20 && rel1 < 0.999,
          "rank-1 leaves real approximation error (>20%) on full-rank matrix");
    check(rel2 < rel1 && rel2 > 0.10,
          "rank-2 reduces error while retaining genuine residual (>10%)");
    check(rel8 < 1e-10, "rank-8 SVD reconstruction is exact (<1e-10)");

    /* A true rank-2 matrix reconstructs exactly at k=2 but not at k=1. */
    double u[16 * 2], v[2 * 8];
    fill_gaussian(u, 16 * 2, 1.0, 101u);
    fill_gaussian(v, 2 * 8, 1.0, 202u);
    for (size_t r = 0; r < m; ++r) {
        for (size_t l = 0; l < n; ++l) {
            mat[r * n + l] = u[r * 2 + 0] * v[0 * 8 + l]
                           + u[r * 2 + 1] * v[1 * 8 + l];
        }
    }
    double low1 = 0.0, low2 = 0.0;
    wubu_flex_svd_rank_k(mat, m, n, 2, approx, &low2, NULL);
    wubu_flex_svd_rank_k(mat, m, n, 1, approx, &low1, NULL);
    printf("  true rank-2 matrix: rank-2 err=%.2e, rank-1 err=%.4f\n", low2, low1);
    check(low2 < 1e-10, "rank-2 SVD recovers a true rank-2 matrix exactly");
    check(low1 > 0.05, "rank-1 of a rank-2 matrix has real residual error");

    free(mat);
    free(approx);
}

static void test_mla(void) {
    printf("\n=== MLA: low-rank KV compression + decoupled GyroRoPE ===\n");
    test_mla_svd_lowrank();
    WuBuMlaCfg cfg;
    wubu_mla_default_cfg(&cfg);
    cfg.d_model = 32;
    cfg.n_heads = 4;
    cfg.d_head = 8;
    cfg.d_latent = 8;
    cfg.d_rope = 4;
    cfg.ball_radius_sq = 0.72;
    cfg.causal = 1;

    WuBuMla mla;
    check(wubu_mla_init(&mla, &cfg, 12345u) == 0, "MLA init");

    double ratio = wubu_mla_kv_compression_ratio(&cfg);
    printf("  KV compression ratio: %.4fx (full=%zu elems, cache=%zu elems)\n",
           ratio, 2 * cfg.n_heads * cfg.d_head, wubu_mla_kv_cache_elements(&cfg));
    check(ratio >= 4.0, "MLA KV compression ratio >= 4.0x");

    size_t T = 8;
    double *h = (double *)calloc(T * cfg.d_model, sizeof(double));
    double *out = (double *)calloc(T * cfg.d_model, sizeof(double));
    if (!h || !out) {
        printf("  [FAIL] allocation\n");
        g_failed++;
        return;
    }
    fill_gaussian(h, T * cfg.d_model, 0.7, 9876u);

    double rec_err = wubu_mla_reconstruction_error(&mla, h, T);
    printf("  MLA absorption parity relative error (W_uk*W_dkv identity): %.3e\n",
           rec_err);
    check(rec_err >= 0.0 && rec_err < 1e-12,
          "MLA absorption parity (W_up*W_down arithmetic identity) < 1e-12");

    double max_bn2 = 0.0;
    check(wubu_mla_forward(&mla, h, T, out, &max_bn2) == 0, "MLA forward");
    printf("  MLA max ball squared norm (bn2): %.6f\n", max_bn2);
    check(isfinite(max_bn2) && max_bn2 < 0.80, "MLA ball interior closure bn2 < 0.80");
    check(wubu_flex_all_finite(out, T * cfg.d_model), "MLA output finite");

    /* Decoupled GyroRoPE: positional keys rotate in tangent space at the
     * origin of the Poincare ball. */
    double qkey[4] = {-0.4, 0.25, 0.2, 0.6};
    double kkey[4] = {0.3, -0.2, 0.5, 0.1};
    double q_rot_a[4], k_rot_a[4], q_rot_b[4], k_rot_b[4];
    double max_rope_rel_err = 0.0;
    for (size_t delta = 1; delta <= 9; delta += 2) {
        for (size_t s = 0; s < 6; ++s) {
            wubu_mla_gyro_rope_tangent(&cfg, qkey, s, q_rot_a);
            wubu_mla_gyro_rope_tangent(&cfg, kkey, s, k_rot_a);
            wubu_mla_gyro_rope_tangent(&cfg, qkey, s + delta, q_rot_b);
            wubu_mla_gyro_rope_tangent(&cfg, kkey, s + delta, k_rot_b);
            double a = wubu_flex_dot(q_rot_a, k_rot_a, cfg.d_rope);
            double b = wubu_flex_dot(q_rot_b, k_rot_b, cfg.d_rope);
            double e = fabs(a - b);
            if (e > max_rope_rel_err) max_rope_rel_err = e;
        }
    }
    printf("  GyroRoPE relative-position invariance max err: %.3e\n", max_rope_rel_err);
    check(max_rope_rel_err < 1e-9, "GyroRoPE relative-position invariance < 1e-9");

    wubu_mla_gyro_rope_tangent(&cfg, qkey, 3, q_rot_a);
    wubu_mla_gyro_rope_tangent(&cfg, kkey, 0, k_rot_a);
    wubu_mla_gyro_rope_tangent(&cfg, qkey, 0, q_rot_b);
    wubu_mla_gyro_rope_tangent(&cfg, kkey, 0, k_rot_b);
    double pos_score_shifted = wubu_flex_dot(q_rot_a, k_rot_a, cfg.d_rope);
    double pos_score_origin = wubu_flex_dot(q_rot_b, k_rot_b, cfg.d_rope);
    check(fabs(pos_score_shifted - pos_score_origin) > 1e-6,
          "decoupled positional keys depend on position");

    double k_point[4];
    check(wubu_mla_gyro_rope(&mla, kkey, 5, k_point) == 0, "GyroRoPE ball lift");
    double rope_bn2 = wubu_flex_norm_sq(k_point, cfg.d_rope);
    printf("  GyroRoPE lifted key bn2: %.6f\n", rope_bn2);
    check(rope_bn2 < 0.80, "GyroRoPE key interior closure");

    free(h);
    free(out);
    wubu_mla_destroy(&mla);
}

/* ==========================================================================
 * Gate 2: Multi-Token Prediction (MTP)
 * ========================================================================== */

static double mtp_eval(WuBuMtp *m, const uint32_t *tokens, size_t T) {
    double loss = 0.0;
    if (wubu_mtp_forward(m, tokens, T, &loss, NULL) != 0) return NAN;
    return loss;
}

/* Deterministic order-2 structured stream: token[t] = token[t-2] + 1 (mod V)
 * with rare stochastic jumps. The next token therefore depends on the token
 * two positions back; the stochastic jumps break any spurious fixed phase
 * offset so the model must rely on causal context rather than memorization. */
static void gen_lag2_stream(uint32_t *tokens, size_t T, uint32_t seed0,
                            uint32_t seed1, uint32_t vocab, uint64_t noise_seed) {
    if (T == 0) return;
    tokens[0] = seed0 % vocab;
    if (T == 1) return;
    tokens[1] = seed1 % vocab;
    uint64_t rng = noise_seed ? noise_seed : 1u;
    for (size_t i = 2; i < T; ++i) {
        uint32_t step = 1u;
        uint64_t r = wubu_flex_splitmix64(&rng);
        if ((r & 31u) == 0u) {
            step = 1u + (uint32_t)((r >> 8) % (vocab - 1u));
        }
        tokens[i] = (tokens[i - 2] + step) % vocab;
    }
}

static void test_mtp(void) {
    printf("\n=== MTP: causal multi-token context + held-out generalization ===\n");
    WuBuMtpCfg cfg;
    wubu_mtp_default_cfg(&cfg);
    cfg.vocab_size = 16;
    cfg.d_model = 16;
    cfg.n_heads = 3;
    cfg.context_window = 2;
    cfg.loss_weight = 1.0;
    cfg.init_std = 0.05;

    WuBuMtp mtp;
    check(wubu_mtp_init(&mtp, &cfg, 777u) == 0,
          "MTP init with causal context window");

    size_t T = 512;
    uint32_t *tokens = (uint32_t *)calloc(T, sizeof(uint32_t));
    if (!tokens) {
        printf("  [FAIL] allocation\n");
        g_failed++;
        return;
    }
    gen_lag2_stream(tokens, T, 0u, 8u, (uint32_t)cfg.vocab_size, 0x51u);

    double per_head[8];
    double loss_initial = 0.0;
    check(wubu_mtp_forward(&mtp, tokens, T, &loss_initial, per_head) == 0,
          "MTP forward (3 heads)");
    printf("  initial joint loss: %.6f  per-head: [%.4f, %.4f, %.4f]\n",
           loss_initial, per_head[0], per_head[1], per_head[2]);

    /* Central finite-difference gradient verification across embed, causal
     * context kernel, prediction heads, and biases. */
    double analytic_loss = 0.0;
    check(wubu_mtp_loss_and_grad(&mtp, tokens, T, &analytic_loss, NULL) == 0,
          "MTP loss and analytic gradient");

    const double h_step = 1e-6;
    double max_fd_err = 0.0;
    size_t n_fd = 0;

    size_t embed_idx[4] = {0u, 3u * cfg.d_model + 5u,
                           9u * cfg.d_model + 11u, 15u * cfg.d_model + 15u};
    for (size_t i = 0; i < 4; ++i) {
        double *p = &mtp.embed[embed_idx[i]];
        double analytic = mtp.g_embed[embed_idx[i]];
        double orig = *p;
        *p = orig + h_step;
        double lp = mtp_eval(&mtp, tokens, T);
        *p = orig - h_step;
        double lm = mtp_eval(&mtp, tokens, T);
        *p = orig;
        double fd = (lp - lm) / (2.0 * h_step);
        double err = fabs(fd - analytic);
        if (err > max_fd_err) max_fd_err = err;
        n_fd++;
    }
    size_t ctx_tot = cfg.context_window * cfg.d_model;
    size_t ctx_idx[4] = {0u, 5u, ctx_tot / 2u + 3u, ctx_tot - 1u};
    for (size_t i = 0; i < 4; ++i) {
        double *p = &mtp.ctx_w[ctx_idx[i]];
        double analytic = mtp.g_ctx_w[ctx_idx[i]];
        double orig = *p;
        *p = orig + h_step;
        double lp = mtp_eval(&mtp, tokens, T);
        *p = orig - h_step;
        double lm = mtp_eval(&mtp, tokens, T);
        *p = orig;
        double fd = (lp - lm) / (2.0 * h_step);
        double err = fabs(fd - analytic);
        if (err > max_fd_err) max_fd_err = err;
        n_fd++;
    }
    size_t wtot = cfg.n_heads * cfg.vocab_size * cfg.d_model;
    size_t whead_idx[4] = {0u,
                           1u * cfg.vocab_size * cfg.d_model + 7u * cfg.d_model + 4u,
                           2u * cfg.vocab_size * cfg.d_model + 13u * cfg.d_model + 2u,
                           wtot - 1u};
    for (size_t i = 0; i < 4; ++i) {
        double *p = &mtp.w_head[whead_idx[i]];
        double analytic = mtp.g_w_head[whead_idx[i]];
        double orig = *p;
        *p = orig + h_step;
        double lp = mtp_eval(&mtp, tokens, T);
        *p = orig - h_step;
        double lm = mtp_eval(&mtp, tokens, T);
        *p = orig;
        double fd = (lp - lm) / (2.0 * h_step);
        double err = fabs(fd - analytic);
        if (err > max_fd_err) max_fd_err = err;
        n_fd++;
    }
    size_t bhead_idx[3] = {0u, cfg.vocab_size + 7u, 2u * cfg.vocab_size + 11u};
    for (size_t i = 0; i < 3; ++i) {
        double *p = &mtp.b_head[bhead_idx[i]];
        double analytic = mtp.g_b_head[bhead_idx[i]];
        double orig = *p;
        *p = orig + h_step;
        double lp = mtp_eval(&mtp, tokens, T);
        *p = orig - h_step;
        double lm = mtp_eval(&mtp, tokens, T);
        *p = orig;
        double fd = (lp - lm) / (2.0 * h_step);
        double err = fabs(fd - analytic);
        if (err > max_fd_err) max_fd_err = err;
        n_fd++;
    }
    printf("  central FD gradient check: %zu entries, max abs err %.3e\n",
           n_fd, max_fd_err);
    check(max_fd_err < 1e-6, "MTP central FD gradient error < 1e-6");

    /* Train the joint MTP objective on the structured stream. */
    size_t steps = 1200;
    double lr = 0.05;
    double loss = loss_initial;
    for (size_t step = 0; step < steps; ++step) {
        if (wubu_mtp_loss_and_grad(&mtp, tokens, T, &loss, NULL) != 0) break;
        if (wubu_mtp_adam_step(&mtp, lr, 0.9, 0.999, 1e-9, 1e-4) != 0) break;
    }
    double loss_final = 0.0;
    if (wubu_mtp_forward(&mtp, tokens, T, &loss_final, per_head) != 0) {
        loss_final = NAN;
    }
    double drop = 1.0 - loss_final / loss_initial;
    printf("  final joint loss: %.6f  drop: %.2f%%  per-head: [%.5f, %.5f, %.5f]\n",
           loss_final, 100.0 * drop, per_head[0], per_head[1], per_head[2]);
    check(isfinite(loss_final) && drop >= 0.85, "MTP training loss drop >= 85%");

    /* Held-out unseen validation sequence from the same structured rule but a
     * different initial state (different phase / offset). */
    size_t Tv = 256;
    uint32_t *heldout = (uint32_t *)calloc(Tv, sizeof(uint32_t));
    if (!heldout) {
        printf("  [FAIL] allocation\n");
        g_failed++;
        free(tokens);
        wubu_mtp_destroy(&mtp);
        return;
    }
    gen_lag2_stream(heldout, Tv, 13u, 3u, (uint32_t)cfg.vocab_size, 0xA3u);
    size_t overlap = 0;
    for (size_t i = 0; i < Tv && i < T; ++i) {
        if (heldout[i] == tokens[i]) overlap++;
    }
    double heldout_loss = 0.0;
    check(wubu_mtp_forward(&mtp, heldout, Tv, &heldout_loss, per_head) == 0,
          "MTP forward on held-out unseen sequence");
    double uniform = log((double)cfg.vocab_size);
    double heldout_gain = 1.0 - heldout_loss / uniform;
    printf("  held-out unseen sequence loss: %.6f  uniform=%.6f  gain=%.2f%% "
           "(positional overlap %zu/%zu)\n",
           heldout_loss, uniform, 100.0 * heldout_gain, overlap, Tv);
    check(heldout_loss <= 0.70 * uniform,
          "MTP held-out loss beats uniform baseline by >= 30%");

    /* Context ablation: zero the causal kernel and confirm the held-out loss
     * degrades, proving the multi-token context carries real signal. */
    size_t ctx_n = cfg.context_window * cfg.d_model;
    double *ctx_save = (double *)calloc(ctx_n, sizeof(double));
    if (ctx_save) {
        memcpy(ctx_save, mtp.ctx_w, ctx_n * sizeof(double));
        memset(mtp.ctx_w, 0, ctx_n * sizeof(double));
    }
    double ablated_loss = 0.0;
    wubu_mtp_forward(&mtp, heldout, Tv, &ablated_loss, per_head);
    if (ctx_save) {
        memcpy(mtp.ctx_w, ctx_save, ctx_n * sizeof(double));
        free(ctx_save);
    }
    printf("  context ablation (ctx_w=0) held-out loss: %.6f\n", ablated_loss);
    check(ablated_loss > heldout_loss * 1.5,
          "zeroing causal context degrades held-out loss");

    free(tokens);
    free(heldout);
    wubu_mtp_destroy(&mtp);
}

/* ==========================================================================
 * Gate 3: R1-Zero / multi-stage GRPO RL
 * ========================================================================== */

static void test_grpo(void) {
    printf("\n=== GRPO: verifiable rewards + PPO clip + KL penalty ===\n");
    WuBuRewardCfg rcfg;
    wubu_reward_default_cfg(&rcfg);
    rcfg.n_values = 8;
    rcfg.w_arithmetic = 0.7;
    rcfg.w_format = 0.2;
    rcfg.w_logic = 0.1;

    WuBuRlPrompt sample;
    sample.left = 3;
    sample.right = 5;
    sample.op = WUBU_REWARD_OP_ADD;
    sample.target = wubu_reward_reference_value(&sample, rcfg.n_values);
    WuBuRewardBreakdown bd;
    check(wubu_reward_oracle(&rcfg, &sample, rcfg.n_values + 0, &bd) == 0 &&
          fabs(bd.arithmetic - 1.0) < 1e-12 &&
          fabs(bd.format - 1.0) < 1e-12 &&
          fabs(bd.logic - 1.0) < 1e-12 &&
          fabs(bd.total - 1.0) < 1e-12,
          "reward oracle: correct formatted answer = 1.0");
    check(wubu_reward_oracle(&rcfg, &sample, 0, &bd) == 0 &&
          fabs(bd.format - 0.0) < 1e-12 &&
          fabs(bd.total - 0.8) < 1e-12,
          "reward oracle: correct raw answer = 0.8");
    check(wubu_reward_oracle(&rcfg, &sample, rcfg.n_values + 1, &bd) == 0 &&
          fabs(bd.logic - 0.0) < 1e-12 &&
          fabs(bd.total - 0.2) < 1e-12,
          "reward oracle: wrong parity formatted answer = 0.2");
    printf("  oracle sample breakdown: arith=%.1f format=%.1f logic=%.1f total=%.3f\n",
           bd.arithmetic, bd.format, bd.logic, bd.total);

    /* Group-relative advantage normalization. */
    double rewards[4] = {0.0, 1.0, 0.0, 1.0};
    double adv[4];
    check(wubu_grpo_group_advantages(rewards, 4, 1e-8, adv) == 0, "group advantages");
    double adv_mean = 0.0, adv_var = 0.0;
    for (size_t i = 0; i < 4; ++i) adv_mean += adv[i];
    adv_mean /= 4.0;
    for (size_t i = 0; i < 4; ++i) {
        double d = adv[i] - adv_mean;
        adv_var += d * d;
    }
    adv_var /= 4.0;
    printf("  advantage normalization: mean=%.3e std=%.6f\n", adv_mean, sqrt(adv_var));
    check(fabs(adv_mean) < 1e-12 && fabs(sqrt(adv_var) - 1.0) < 1e-6,
          "group-relative advantages have zero mean and unit std");

    /* PPO clip + KL penalty helpers. */
    check(fabs(wubu_ppo_clipped_surrogate(2.0, 1.0, 0.2) - 1.2) < 1e-12 &&
          fabs(wubu_ppo_clipped_surrogate(0.5, -1.0, 0.2) + 0.8) < 1e-12 &&
          fabs(wubu_ppo_clipped_surrogate(0.5, 1.0, 0.2) - 0.5) < 1e-12,
          "PPO clipped surrogate matches min(rA, clip(r)A)");
    double p_a[2] = {0.9, 0.1};
    double p_ref[2] = {0.5, 0.5};
    double kl = 0.0;
    double kl_manual = 0.9 * log(1.8) + 0.1 * log(0.2);
    check(wubu_grpo_kl_divergence(p_a, p_ref, 2, &kl) == 0 &&
          fabs(kl - kl_manual) < 1e-12 && kl > 0.0,
          "KL divergence matches closed form");
    printf("  KL(0.9|0.5) = %.6f, clip=0.2 surrogate checks OK\n", kl);

    size_t n_values = 8;
    size_t n_prompts = 24;
    WuBuRlPrompt *prompts = (WuBuRlPrompt *)calloc(n_prompts, sizeof(WuBuRlPrompt));
    if (!prompts) {
        printf("  [FAIL] allocation\n");
        g_failed++;
        return;
    }
    for (size_t q = 0; q < n_prompts; ++q) {
        prompts[q].left = (uint32_t)(q % n_values);
        prompts[q].right = (uint32_t)((q * 3u + 1u) % n_values);
        prompts[q].op = (q % 2u == 0u) ? WUBU_REWARD_OP_ADD : WUBU_REWARD_OP_SUB;
        prompts[q].target = wubu_reward_reference_value(&prompts[q], n_values);
    }

    WuBuGrpoPolicyCfg pcfg;
    wubu_grpo_policy_default_cfg(&pcfg);
    pcfg.n_prompts = n_prompts;
    pcfg.n_values = n_values;
    pcfg.d_state = 16;
    pcfg.c = 0.25;
    pcfg.ball_radius_sq = 0.72;
    pcfg.logit_scale = 8.0;
    pcfg.init_std = 0.05;

    WuBuGrpoPolicy policy;
    check(wubu_grpo_policy_init(&policy, &pcfg, 4242u) == 0, "GRPO policy init");
    double reward_initial = wubu_grpo_expected_reward(&policy, prompts, n_prompts, &rcfg);
    double bn2_initial = wubu_grpo_policy_max_bn2(&policy);
    printf("  initial expected reward: %.4f  max bn2: %.6f\n",
           reward_initial, bn2_initial);
    check(reward_initial >= 0.0 && reward_initial <= 0.25,
          "initial expected reward <= 0.25");
    check(isfinite(bn2_initial) && bn2_initial < 0.80, "initial ball closure bn2 < 0.80");

    /* Frozen reference policy for the KL penalty. */
    size_t state_n = pcfg.n_prompts * pcfg.d_state;
    size_t action_n = policy.n_actions * pcfg.d_state;
    double *ref_state = (double *)calloc(state_n, sizeof(double));
    double *ref_action = (double *)calloc(action_n, sizeof(double));
    if (!ref_state || !ref_action) {
        printf("  [FAIL] allocation\n");
        g_failed++;
        return;
    }
    memcpy(ref_state, policy.state, state_n * sizeof(double));
    memcpy(ref_action, policy.action, action_n * sizeof(double));

    WuBuGrpoStageCfg base;
    wubu_grpo_stage_default_cfg(&base);

    WuBuGrpoStage stages[3];
    memset(stages, 0, sizeof(stages));

    stages[0].iterations = 80;
    stages[0].stage = base;
    stages[0].stage.group_size = 16;
    stages[0].stage.ppo_epochs = 2;
    stages[0].stage.clip_eps = 0.20;
    stages[0].stage.kl_coef = 0.002;
    stages[0].stage.lr = 0.9;
    stages[0].stage.grad_clip = 5.0;
    stages[0].stage.max_norm_sq = 0.72;

    stages[1].iterations = 60;
    stages[1].stage = base;
    stages[1].stage.group_size = 16;
    stages[1].stage.ppo_epochs = 2;
    stages[1].stage.clip_eps = 0.15;
    stages[1].stage.kl_coef = 0.001;
    stages[1].stage.lr = 0.5;
    stages[1].stage.grad_clip = 5.0;
    stages[1].stage.max_norm_sq = 0.72;

    stages[2].iterations = 40;
    stages[2].stage = base;
    stages[2].stage.group_size = 8;
    stages[2].stage.ppo_epochs = 1;
    stages[2].stage.clip_eps = 0.10;
    stages[2].stage.kl_coef = 0.0005;
    stages[2].stage.lr = 0.25;
    stages[2].stage.grad_clip = 5.0;
    stages[2].stage.max_norm_sq = 0.72;

    double stage_rewards[3];
    double last_kl = 0.0, last_clip = 0.0;
    int all_finite = 1;
    for (size_t s = 0; s < 3; ++s) {
        WuBuGrpoStats st;
        memset(&st, 0, sizeof(st));
        int rc = wubu_grpo_run_stage(&policy, prompts, n_prompts, &rcfg,
                                     &stages[s], ref_state, ref_action, &st);
        if (rc != 0 || !st.finite) all_finite = 0;
        stage_rewards[s] = wubu_grpo_expected_reward(&policy, prompts, n_prompts, &rcfg);
        last_kl = st.mean_kl;
        last_clip = st.clip_fraction;
        printf("  stage %zu (%zu iters): expected reward %.4f  mean_kl %.5f  clip_frac %.3f  max_bn2 %.5f\n",
               s + 1, stages[s].iterations, stage_rewards[s], st.mean_kl,
               st.clip_fraction, st.max_bn2);
    }

    double reward_final = wubu_grpo_expected_reward(&policy, prompts, n_prompts, &rcfg);
    double bn2_final = wubu_grpo_policy_max_bn2(&policy);
    printf("  reward climb: %.4f -> %.4f  (max_bn2=%.6f, mean_kl=%.5f, clip_frac=%.3f)\n",
           reward_initial, reward_final, bn2_final, last_kl, last_clip);
    check(all_finite && wubu_grpo_policy_all_finite(&policy),
          "GRPO training zero NaN/Inf");
    check(reward_final >= 0.90, "GRPO expected reward >= 0.90 post-RL");
    check(isfinite(bn2_final) && bn2_final < 0.80,
          "GRPO interior ball closure bn2 < 0.80");

    /* Cold-start supervised stage (R1 pipeline companion), verified separately. */
    WuBuGrpoPolicy cold;
    check(wubu_grpo_policy_init(&cold, &pcfg, 99u) == 0, "cold-start policy init");
    uint32_t *targets = (uint32_t *)calloc(n_prompts, sizeof(uint32_t));
    if (targets) {
        for (size_t q = 0; q < n_prompts; ++q) {
            targets[q] = (uint32_t)(n_values + prompts[q].target);
        }
        int rc = wubu_grpo_cold_start(&cold, prompts, targets, n_prompts, 1.0, 200, 0.72);
        size_t correct = 0;
        double *probs = (double *)calloc(cold.n_actions, sizeof(double));
        for (size_t q = 0; q < n_prompts; ++q) {
            if (wubu_grpo_policy_probs(&cold, q, probs) == 0) {
                size_t best = 0;
                if (wubu_flex_argmax(probs, cold.n_actions, &best) == 0 &&
                    best == targets[q]) {
                    correct++;
                }
            }
        }
        printf("  cold-start supervised accuracy: %zu/%zu\n", correct, n_prompts);
        check(rc == 0 && correct == n_prompts, "cold-start supervised stage reaches 100%");
        free(probs);
    }
    free(targets);

    free(ref_state);
    free(ref_action);
    free(prompts);
    wubu_grpo_policy_destroy(&cold);
    wubu_grpo_policy_destroy(&policy);
}

/* ==========================================================================
 * Gate 4: GRPO unseen-prompt generalization via shared feature encoder
 * ========================================================================== */

static void test_grpo_unseen_prompts(void) {
    printf("\n=== GRPO: unseen-prompt generalization (shared feature encoder) ===\n");
    const size_t n_values = 8;
    WuBuRewardCfg rcfg;
    wubu_reward_default_cfg(&rcfg);
    rcfg.n_values = n_values;
    rcfg.w_arithmetic = 0.7;
    rcfg.w_format = 0.2;
    rcfg.w_logic = 0.1;

    const size_t n_train = 20;
    const size_t n_eval = 8;
    WuBuRlPrompt train[20];
    WuBuRlPrompt heldout[8];
    size_t n_tr = 0, n_he = 0, pool = 0;
    for (uint32_t l = 0; l < 6u; ++l) {
        for (uint32_t r = 0; r < 6u; ++r) {
            if (l + r >= (uint32_t)n_values) continue;
            WuBuRlPrompt pr;
            pr.left = l;
            pr.right = r;
            pr.op = WUBU_REWARD_OP_ADD;
            pr.target = wubu_reward_reference_value(&pr, n_values);
            if (pool % 4u == 0u) {
                if (n_he < n_eval) heldout[n_he++] = pr;
            } else {
                if (n_tr < n_train) train[n_tr++] = pr;
            }
            pool++;
        }
    }
    printf("  valid ADD prompt pool: %zu; train=%zu held-out=%zu\n",
           pool, n_tr, n_he);
    check(n_tr == n_train && n_he == n_eval,
          "built 20 train + 8 held-out unseen ADD prompts");

    size_t n_diff = 0;
    for (size_t i = 0; i < n_he; ++i) {
        int seen = 0;
        for (size_t j = 0; j < n_tr; ++j) {
            if (train[j].left == heldout[i].left &&
                train[j].right == heldout[i].right &&
                train[j].op == heldout[i].op) {
                seen = 1;
                break;
            }
        }
        if (!seen) n_diff++;
    }
    check(n_diff == n_eval, "all held-out prompts are unseen");

    WuBuGrpoPolicyCfg pcfg;
    wubu_grpo_policy_default_cfg(&pcfg);
    pcfg.n_prompts = n_train;
    pcfg.n_values = n_values;
    pcfg.d_state = 16;
    pcfg.c = 0.25;
    pcfg.ball_radius_sq = 0.72;
    pcfg.logit_scale = 8.0;
    pcfg.init_std = 0.1;
    pcfg.n_features = wubu_grpo_prompt_feature_count(n_values);

    WuBuGrpoPolicy policy;
    check(wubu_grpo_policy_init(&policy, &pcfg, 31337u) == 0,
          "GRPO shared feature-encoder policy init");
    double r_init = wubu_grpo_expected_reward(&policy, train, n_train, &rcfg);
    printf("  initial train expected reward: %.4f\n", r_init);
    check(r_init >= 0.0 && r_init <= 0.35,
          "initial shared-encoder policy is near chance");

    /* Supervised warm start on the 20 training prompts. */
    uint32_t *targets = (uint32_t *)calloc(n_train, sizeof(uint32_t));
    if (targets) {
        for (size_t q = 0; q < n_train; ++q) {
            targets[q] = (uint32_t)(n_values + train[q].target);
        }
        int cs = wubu_grpo_cold_start(&policy, train, targets, n_train,
                                      1.0, 15000, 0.72);
        check(cs == 0, "feature-encoder cold start on training prompts");
        free(targets);
    }

    /* GRPO refinement stage on the same 20 training prompts. */
    WuBuGrpoStageCfg base;
    wubu_grpo_stage_default_cfg(&base);
    WuBuGrpoStage st;
    memset(&st, 0, sizeof(st));
    st.iterations = 10;
    st.stage = base;
    st.stage.group_size = 16;
    st.stage.ppo_epochs = 2;
    st.stage.clip_eps = 0.20;
    st.stage.kl_coef = 0.0;
    st.stage.lr = 0.1;
    st.stage.grad_clip = 5.0;
    st.stage.max_norm_sq = 0.72;
    WuBuGrpoStats stats;
    memset(&stats, 0, sizeof(stats));
    int rc = wubu_grpo_run_stage(&policy, train, n_train, &rcfg, &st,
                                 NULL, NULL, &stats);
    check(rc == 0 && stats.finite, "GRPO stage on feature-encoder policy finite");

    double r_train = wubu_grpo_expected_reward(&policy, train, n_train, &rcfg);
    double r_unseen = wubu_grpo_expected_reward(&policy, heldout, n_eval, &rcfg);
    double bn2 = wubu_grpo_policy_max_bn2(&policy);
    printf("  train expected reward: %.4f | unseen-prompt expected reward: %.4f "
           "| max_bn2: %.6f\n", r_train, r_unseen, bn2);
    check(r_unseen >= 0.80,
          "unseen-prompt expected reward >= 0.80");
    check(isfinite(bn2) && bn2 < 0.80,
          "feature-encoder ball closure bn2 < 0.80");

    wubu_grpo_policy_destroy(&policy);
}

/* ==========================================================================
 * Gate 5: CanvasGPT pages nested inside Poincare balls
 * ========================================================================== */

typedef struct {
    size_t leaf_ids[32];
    double leaf_x[32];
    double leaf_y[32];
    double leaf_x0[32];
    double leaf_x1[32];
    double leaf_y0[32];
    double leaf_y1[32];
    size_t n_leaves;
} SpatialTree;

static int grow_spatial_tree(WuBuCanvas *cv, size_t parent,
                             double x0, double y0, double x1, double y1,
                             size_t depth, size_t depth_limit, int split_x,
                             SpatialTree *tree) {
    double xmid = 0.5 * (x0 + x1);
    double ymid = 0.5 * (y0 + y1);
    for (int branch = 0; branch < 2; ++branch) {
        double cx0 = x0, cx1 = x1, cy0 = y0, cy1 = y1;
        if (split_x) {
            if (branch == 0) cx1 = xmid;
            else cx0 = xmid;
        } else {
            if (branch == 0) cy1 = ymid;
            else cy0 = ymid;
        }
        double ax = 0.5 * (cx0 + cx1);
        double ay = 0.5 * (cy0 + cy1);
        size_t id;
        if (wubu_canvas_add_page(cv, parent, ax, ay, &id) != 0) return -1;
        if (depth + 1 == depth_limit) {
            if (tree->n_leaves >= 32) return -1;
            size_t k = tree->n_leaves++;
            tree->leaf_ids[k] = id;
            tree->leaf_x[k] = ax;
            tree->leaf_y[k] = ay;
            tree->leaf_x0[k] = cx0;
            tree->leaf_x1[k] = cx1;
            tree->leaf_y0[k] = cy0;
            tree->leaf_y1[k] = cy1;
        } else {
            if (grow_spatial_tree(cv, id, cx0, cy0, cx1, cy1,
                                  depth + 1, depth_limit, !split_x, tree) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

static double attn_scalar_loss(const WuBuCanvasPage *page, const double *query,
                               double temperature, const double *d_attended) {
    double *attended = (double *)calloc(page->cell_dim, sizeof(double));
    if (!attended) return NAN;
    double loss = NAN;
    if (wubu_canvas_spatial_attention_fwd(page, query, temperature,
                                          attended, NULL) == 0) {
        loss = 0.0;
        for (size_t k = 0; k < page->cell_dim; ++k) {
            loss += d_attended[k] * attended[k];
        }
    }
    free(attended);
    return loss;
}

static void test_canvas(void) {
    printf("\n=== CanvasGPT: nested 2D canvas pages inside balls ===\n");
    WuBuCanvasCfg cfg;
    wubu_canvas_default_cfg(&cfg);
    cfg.grid_w = 4;
    cfg.grid_h = 4;
    cfg.cell_dim = 3;
    cfg.coord_dim = 4;
    cfg.max_pages = 64;
    cfg.max_depth = 6;
    cfg.max_children = 4;
    cfg.c_root = 0.25;
    cfg.c_depth_decay = 0.75;
    cfg.ball_radius_sq = 0.72;
    cfg.coord_scale = 0.6;
    cfg.coord_harmonic_decay = 0.15;
    cfg.coord_freq = 1.7;

    WuBuCanvas cv;
    check(wubu_canvas_init(&cv, &cfg) == 0, "canvas init");

    size_t root_id;
    check(wubu_canvas_add_page(&cv, SIZE_MAX, 0.0, 0.0, &root_id) == 0 &&
          root_id == 0 && cv.pages[0].depth == 0,
          "root page created at depth 0");

    SpatialTree tree;
    memset(&tree, 0, sizeof(tree));
    check(grow_spatial_tree(&cv, 0, -1.0, -1.0, 1.0, 1.0, 0, 4, 1, &tree) == 0,
          "built 4-level binary spatial page tree");
    printf("  pages: %zu total, %zu leaves at depth 4\n", cv.n_pages, tree.n_leaves);
    check(cv.n_pages == 31 && tree.n_leaves == 16,
          "hierarchical canvas has 16 nested leaves (>= 16 pages)");

    double max_coord_bn2 = 0.0;
    int deeper_ok = 1;
    double c_depth1 = 0.0, c_depth4 = 0.0;
    int have_d1 = 0, have_d4 = 0;
    for (size_t i = 0; i < cv.n_pages; ++i) {
        double bn2 = wubu_canvas_max_coord_bn2(&cv, i);
        if (bn2 > max_coord_bn2) max_coord_bn2 = bn2;
        if (cv.pages[i].depth == 1) { c_depth1 = cv.pages[i].c; have_d1 = 1; }
        if (cv.pages[i].depth == 4) { c_depth4 = cv.pages[i].c; have_d4 = 1; }
    }
    if (!have_d1 || !have_d4 || !(c_depth4 < c_depth1)) deeper_ok = 0;
    printf("  coordinate ball embeddings max bn2: %.6f\n", max_coord_bn2);
    printf("  ball curvature depth1=%.5f -> depth4=%.5f (deeper balls)\n",
           c_depth1, c_depth4);
    check(max_coord_bn2 < 0.80, "canvas coordinate embeddings interior closure bn2 < 0.80");
    check(deeper_ok, "child sub-pages live on deeper balls (c decreases with depth)");

    /* Hierarchical spatial retrieval over all 16 nested leaves. */
    size_t retrieved_ok = 0;
    for (size_t k = 0; k < tree.n_leaves; ++k) {
        double jitter_x = 0.08 * (tree.leaf_x1[k] - tree.leaf_x0[k]);
        double jitter_y = 0.08 * (tree.leaf_y1[k] - tree.leaf_y0[k]);
        WuBuCanvasQuery query;
        query.x = tree.leaf_x[k] + jitter_x;
        query.y = tree.leaf_y[k] - jitter_y;
        query.depth = 4;
        size_t found = SIZE_MAX;
        if (wubu_canvas_retrieve(&cv, &query, &found) == 0 &&
            found == tree.leaf_ids[k]) {
            retrieved_ok++;
        }
    }
    printf("  hierarchical retrieval accuracy: %zu/%zu (%.1f%%)\n",
           retrieved_ok, tree.n_leaves,
           100.0 * (double)retrieved_ok / (double)tree.n_leaves);
    check(retrieved_ok == tree.n_leaves && tree.n_leaves >= 16,
          "100% hierarchical retrieval across >= 16 nested pages");

    /* Lossless RGB patch write/read roundtrip + cursor patch. */
    size_t page_id = tree.leaf_ids[0];
    size_t pw = 3, ph = 2;
    size_t patch_vals = pw * ph * cfg.cell_dim;
    double *patch_w = (double *)calloc(patch_vals, sizeof(double));
    double *patch_r = (double *)calloc(patch_vals, sizeof(double));
    if (!patch_w || !patch_r) {
        printf("  [FAIL] allocation\n");
        g_failed++;
        return;
    }
    for (size_t i = 0; i < patch_vals; ++i) {
        patch_w[i] = (double)(i * 7 % 23) / 23.0 + 0.125;
    }
    int wr_ok = wubu_canvas_patch_write(&cv, page_id, 1, 1, pw, ph, patch_w) == 0;
    int rd_ok = wubu_canvas_patch_read(&cv, page_id, 1, 1, pw, ph, patch_r) == 0;
    size_t match = 0;
    for (size_t i = 0; i < patch_vals; ++i) {
        if (patch_r[i] == patch_w[i]) match++;
    }
    printf("  RGB patch write/read lossless: %zu/%zu values exact (%.1f%%)\n",
           match, patch_vals, 100.0 * (double)match / (double)patch_vals);
    check(wr_ok && rd_ok && match == patch_vals,
          "100% lossless RGB page patch write/read roundtrip");

    double token_patch[12] = {11.0, 42.0, 7.0, 255.0, 3.0, 9.0,
                              17.0, 88.0, 1.0, 2.0, 4.0, 8.0};
    double token_read[12];
    memset(token_read, 0, sizeof(token_read));
    check(wubu_canvas_cursor_set(&cv, page_id, 2, 2) == 0 &&
          wubu_canvas_cursor_patch_write(&cv, page_id, 2, 2, token_patch) == 0 &&
          wubu_canvas_cursor_patch_read(&cv, page_id, 2, 2, token_read) == 0 &&
          memcmp(token_patch, token_read, sizeof(token_patch)) == 0,
          "100% lossless cursor token patch write/read roundtrip");

    /* Snapshot / diff / restore. */
    WuBuCanvasSnapshot snap;
    check(wubu_canvas_snapshot_take(&cv, page_id, &snap) == 0, "snapshot taken");
    double new_cell[3] = {0.91, 0.42, 0.77};
    check(wubu_canvas_cell_write(&cv, page_id, 0, 0, new_cell) == 0, "cell edit");

    size_t n_cells = cfg.grid_w * cfg.grid_h;
    double *cell_diff = (double *)calloc(n_cells * cfg.cell_dim, sizeof(double));
    uint8_t *changed = (uint8_t *)calloc(n_cells, sizeof(uint8_t));
    if (!cell_diff || !changed) {
        printf("  [FAIL] allocation\n");
        g_failed++;
        return;
    }
    check(wubu_canvas_diff(&snap, &cv, page_id, cell_diff, changed) == 0, "diff computed");
    size_t changed_count = 0;
    for (size_t c = 0; c < n_cells; ++c) changed_count += changed[c] ? 1u : 0u;
    printf("  snapshot diff changed cells: %zu\n", changed_count);
    check(changed_count == 1 && changed[0] == 1,
          "diff identifies exactly the edited cell");

    double bdiff = fabs(cell_diff[0] - (new_cell[0] - snap.cells[0]));
    check(bdiff < 1e-15, "diff values match edited minus snapshot");

    check(wubu_canvas_snapshot_restore(&cv, &snap) == 0, "snapshot restore");
    size_t restore_match = 0;
    size_t total_vals = n_cells * cfg.cell_dim;
    for (size_t i = 0; i < total_vals; ++i) {
        if (cv.pages[page_id].cells[i] == snap.cells[i]) restore_match++;
    }
    printf("  snapshot restore lossless: %zu/%zu values exact\n", restore_match, total_vals);
    check(restore_match == total_vals, "100% lossless snapshot restore");

    /* Spatial attention FD gradient check. */
    const WuBuCanvasPage *pg = &cv.pages[page_id];
    size_t cd = cfg.coord_dim;
    double *query = (double *)calloc(cd, sizeof(double));
    double *attended = (double *)calloc(cfg.cell_dim, sizeof(double));
    double *weights = (double *)calloc(n_cells, sizeof(double));
    double *d_att = (double *)calloc(cfg.cell_dim, sizeof(double));
    double *d_query = (double *)calloc(cd, sizeof(double));
    double *d_cells = (double *)calloc(n_cells * cfg.cell_dim, sizeof(double));
    if (!query || !attended || !weights || !d_att || !d_query || !d_cells) {
        printf("  [FAIL] allocation\n");
        g_failed++;
        return;
    }
    wubu_canvas_coord_embed(&cv, pg->c, 0.23, -0.41, query);
    d_att[0] = 0.7;
    d_att[1] = -0.3;
    d_att[2] = 0.5;

    double temperature = 0.5;
    int fwd_ok = wubu_canvas_spatial_attention_fwd(pg, query, temperature,
                                                   attended, weights) == 0;
    double wsum = 0.0;
    int w_nonneg = 1;
    for (size_t j = 0; j < n_cells; ++j) {
        wsum += weights[j];
        if (weights[j] < 0.0) w_nonneg = 0;
    }
    check(fwd_ok && fabs(wsum - 1.0) < 1e-12 && w_nonneg,
          "spatial attention weights form a valid distribution");

    check(wubu_canvas_spatial_attention_bwd(pg, query, temperature, d_att,
                                            d_query, d_cells) == 0,
          "spatial attention backward");

    const double hfd = 1e-6;
    double max_fd = 0.0;
    size_t n_fd = 0;
    for (size_t i = 0; i < cd; ++i) {
        double orig = query[i];
        query[i] = orig + hfd;
        double lp = attn_scalar_loss(pg, query, temperature, d_att);
        query[i] = orig - hfd;
        double lm = attn_scalar_loss(pg, query, temperature, d_att);
        query[i] = orig;
        double fd = (lp - lm) / (2.0 * hfd);
        double err = fabs(fd - d_query[i]);
        if (err > max_fd) max_fd = err;
        n_fd++;
    }
    size_t cell_vals = n_cells * cfg.cell_dim;
    for (size_t i = 0; i < cell_vals; ++i) {
        double orig = cv.pages[page_id].cells[i];
        cv.pages[page_id].cells[i] = orig + hfd;
        double lp = attn_scalar_loss(&cv.pages[page_id], query, temperature, d_att);
        cv.pages[page_id].cells[i] = orig - hfd;
        double lm = attn_scalar_loss(&cv.pages[page_id], query, temperature, d_att);
        cv.pages[page_id].cells[i] = orig;
        double fd = (lp - lm) / (2.0 * hfd);
        double err = fabs(fd - d_cells[i]);
        if (err > max_fd) max_fd = err;
        n_fd++;
    }
    printf("  spatial attention FD check: %zu entries, max abs err %.3e\n", n_fd, max_fd);
    check(max_fd < 1e-6, "spatial attention FD gradient error < 1e-6");

    free(cell_diff);
    free(changed);
    free(query);
    free(attended);
    free(weights);
    free(d_att);
    free(d_query);
    free(d_cells);
    free(patch_w);
    free(patch_r);
    wubu_canvas_snapshot_destroy(&snap);
    wubu_canvas_destroy(&cv);
}

/* Telemetry accessor exposed by src/wubu_flex_train.c for MTP acceptance. */
int wubu_mtp_telemetry_get(size_t head, double *out_acceptance,
                           double *out_entropy, double *out_tv);

/* ==========================================================================
 * Boundary + finite evidence gate:
 * GAP-0191 GAP-0221 GAP-0231 GAP-0401 GAP-0411 GAP-0421
 * ========================================================================== */
static void test_flex_boundary_evidence(void) {
    printf("\n=== Flex-train boundary + finite evidence ===\n");

    /* GAP-0191: empty, singleton, unaligned, non-multiple-width and
     * capacity-limit boundary inputs for the Poincare ball helpers. */
    double zero_vec[1] = {0.0};
    check(wubu_flex_poincare_dist(0.25, zero_vec, zero_vec, 0) == 0.0,
          "GAP-0191 poincare empty dimension boundary");
    double ball_one[1] = {2.0};
    wubu_flex_ball_project(0.25, ball_one, 1, 0.25);
    check(isfinite(ball_one[0]) && ball_one[0] * ball_one[0] <= 0.25 + 1e-9,
          "GAP-0191 ball project singleton boundary");
    double unaligned_buf[9] = {0.0, 1.0, -2.0, 0.5, 0.25, -0.5, 1.5, 0.5, 0.0};
    double *u_off = unaligned_buf + 1;
    double *v_off = unaligned_buf + 2;
    double d_unaligned = wubu_flex_poincare_dist(0.25, u_off, v_off, 7);
    check(isfinite(d_unaligned) && d_unaligned >= 0.0,
          "GAP-0191 poincare unaligned non-multiple-width edge");
    wubu_flex_ball_project(0.25, u_off, 7, 0.72);
    check(isfinite(u_off[6]), "GAP-0191 ball project unaligned edge");
    double svd_mat[15] = {0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8,
                          0.9, -0.1, 0.2, -0.3, 0.4, -0.5, 0.6};
    double svd_approx[15];
    double svd_err = 0.0;
    check(wubu_flex_svd_rank_k(svd_mat, 5, 3, 0, svd_approx, &svd_err, NULL) == 0 &&
          isfinite(svd_err), "GAP-0191 svd empty rank boundary");
    check(wubu_flex_svd_rank_k(svd_mat, 5, 3, 9, svd_approx, &svd_err, NULL) == 0 &&
          isfinite(svd_err), "GAP-0191 svd capacity-limit rank boundary");
    double svd_unaligned[16];
    for (size_t i = 0; i < 16; ++i) svd_unaligned[i] = 0.25 + 0.1 * (double)(i % 5);
    check(wubu_flex_svd_rank_k(svd_unaligned + 1, 5, 3, 2, svd_approx, &svd_err,
                               NULL) == 0 && isfinite(svd_err),
          "GAP-0191 svd unaligned non-multiple-width boundary");
    check(wubu_flex_svd_rank_k(NULL, 0, 0, 1, NULL, &svd_err, NULL) != 0,
          "GAP-0191 svd empty operand boundary");

    /* GAP-0221: MLA empty/singleton/capacity-limit boundary shapes. */
    WuBuMlaCfg mcfg;
    wubu_mla_default_cfg(&mcfg);
    mcfg.d_model = 8;
    mcfg.n_heads = 2;
    mcfg.d_head = 4;
    mcfg.d_latent = 2;
    mcfg.d_rope = 2;
    mcfg.causal = 1;
    WuBuMla mla;
    check(wubu_mla_init(&mla, &mcfg, 7u) == 0, "GAP-0221 MLA init");
    double mh[17];
    for (size_t i = 0; i < 17; ++i) mh[i] = 0.05 * (double)(i % 5) - 0.1;
    double mo[16], mlat[2], mk[8], mv[8];
    double mbn2 = 0.0;
    check(wubu_mla_forward(&mla, mh, 0, mo, &mbn2) != 0,
          "GAP-0221 MLA empty sequence boundary");
    check(wubu_mla_forward(&mla, mh, 1, mo, &mbn2) == 0 && isfinite(mbn2),
          "GAP-0221 MLA singleton sequence boundary");
    check(wubu_mla_forward(&mla, mh + 1, 2, mo, &mbn2) == 0,
          "GAP-0221 MLA unaligned non-multiple-width boundary");
    check(wubu_mla_forward(&mla, mh, SIZE_MAX, mo, &mbn2) != 0,
          "GAP-0221 MLA capacity-limit length boundary");
    check(wubu_mla_compress(&mla, mh + 1, mlat) == 0 &&
          wubu_mla_expand_kv(&mla, mlat, mk, mv) == 0,
          "GAP-0221 MLA compress/expand boundary");
    check(wubu_mla_kv_compression_ratio(&mcfg) >= 4.0,
          "GAP-0221 MLA capacity-limit KV ratio boundary");
    check(wubu_mla_kv_compression_ratio(NULL) == 0.0,
          "GAP-0221 MLA null ratio boundary");
    wubu_mla_destroy(&mla);

    /* GAP-0231: MTP empty/singleton/non-multiple/capacity-limit shapes and
     * acceptance + entropy telemetry. */
    WuBuMtpCfg tcfg;
    wubu_mtp_default_cfg(&tcfg);
    tcfg.vocab_size = 8;
    tcfg.d_model = 4;
    tcfg.n_heads = 3;
    tcfg.context_window = 3;
    WuBuMtp mtp;
    check(wubu_mtp_init(&mtp, &tcfg, 11u) == 0, "GAP-0231 MTP init");
    uint32_t toks[5] = {1u, 2u, 3u, 4u, 5u};
    double tloss = 0.0, per_head[3] = {0.0, 0.0, 0.0};
    check(wubu_mtp_forward(&mtp, toks, 0, &tloss, per_head) != 0,
          "GAP-0231 MTP empty sequence boundary");
    check(wubu_mtp_forward(&mtp, toks, 1, &tloss, per_head) == 0 && isfinite(tloss),
          "GAP-0231 MTP singleton sequence boundary");
    check(wubu_mtp_loss_and_grad(&mtp, toks, 5, &tloss, per_head) == 0,
          "GAP-0231 MTP non-multiple horizon boundary");
    check(wubu_mtp_adam_step(&mtp, 1e-2, 0.9, 0.999, 1e-8, 0.0) == 0,
          "GAP-0231 MTP adam step boundary");
    uint32_t cap_toks[2] = {1u, (uint32_t)tcfg.vocab_size + 3u};
    check(wubu_mtp_loss_and_grad(&mtp, cap_toks, 2, &tloss, per_head) != 0,
          "GAP-0231 MTP capacity-limit token boundary");
    double macc = 0.0, ment = 0.0, mtv = 0.0;
    check(wubu_mtp_telemetry_get(0, &macc, &ment, &mtv) == 0 &&
          isfinite(macc) && macc >= 0.0 && macc <= 1.0 &&
          isfinite(ment) && ment >= 0.0,
          "GAP-0231 MTP acceptance + entropy telemetry boundary");
    wubu_mtp_destroy(&mtp);

    /* GAP-0401: GRPO advantages and KL boundary shapes. */
    double adv_one[1] = {1.0};
    double adv_out[1] = {1.0};
    check(wubu_grpo_group_advantages(NULL, 0, 1e-8, adv_out) != 0,
          "GAP-0401 GRPO advantage empty group boundary");
    check(wubu_grpo_group_advantages(adv_one, 1, 1e-8, adv_out) == 0 &&
          adv_out[0] == 0.0,
          "GAP-0401 GRPO advantage singleton zero-variance boundary");
    double kl_out = 0.0;
    check(wubu_grpo_kl_divergence(adv_one, adv_one, 0, &kl_out) != 0,
          "GAP-0401 GRPO KL empty vector boundary");
    double p_a[2] = {0.5, 0.5}, p_b[2] = {0.25, 0.75};
    check(wubu_grpo_kl_divergence(p_a, p_b, 2, &kl_out) == 0 && isfinite(kl_out),
          "GAP-0401 GRPO KL boundary finite");

    /* GAP-0411: GRPO policy probability/finiteness/stage boundary shapes. */
    WuBuGrpoPolicyCfg pcfg;
    wubu_grpo_policy_default_cfg(&pcfg);
    pcfg.n_prompts = 2;
    pcfg.n_values = 4;
    pcfg.d_state = 8;
    pcfg.c = 0.25;
    pcfg.ball_radius_sq = 0.72;
    pcfg.logit_scale = 8.0;
    pcfg.init_std = 0.05;
    WuBuGrpoPolicy pol;
    check(wubu_grpo_policy_init(&pol, &pcfg, 5u) == 0, "GAP-0411 GRPO policy init");
    double probs[8];
    check(wubu_grpo_policy_probs(&pol, 0, probs) == 0,
          "GAP-0411 GRPO policy probs boundary");
    check(wubu_grpo_policy_probs(&pol, pcfg.n_prompts, probs) != 0,
          "GAP-0411 GRPO policy probs capacity-limit prompt boundary");
    check(wubu_grpo_policy_all_finite(NULL) == 0,
          "GAP-0411 GRPO policy null all_finite boundary");
    check(wubu_grpo_policy_all_finite(&pol) == 1,
          "GAP-0411 GRPO policy finite boundary");
    WuBuRewardCfg rcfg;
    wubu_reward_default_cfg(&rcfg);
    rcfg.n_values = 4;
    WuBuRlPrompt rp[2];
    for (size_t q = 0; q < 2; ++q) {
        rp[q].left = 1u + (uint32_t)q;
        rp[q].right = 3u;
        rp[q].op = WUBU_REWARD_OP_ADD;
        rp[q].target = wubu_reward_reference_value(&rp[q], rcfg.n_values);
    }
    WuBuGrpoStage stage;
    memset(&stage, 0, sizeof(stage));
    wubu_grpo_stage_default_cfg(&stage.stage);
    stage.iterations = 0;
    check(wubu_grpo_run_stage(&pol, rp, 2, &rcfg, &stage, NULL, NULL, NULL) != 0,
          "GAP-0411 GRPO stage empty-iteration boundary");
    stage.iterations = 1;
    check(wubu_grpo_run_stage(&pol, rp, 0, &rcfg, &stage, NULL, NULL, NULL) != 0,
          "GAP-0411 GRPO stage empty-prompt boundary");
    wubu_grpo_policy_destroy(&pol);

    /* GAP-0421: verifier reward oracle boundary + finite weight guard. */
    WuBuRlPrompt sample;
    sample.left = 3u;
    sample.right = 5u;
    sample.op = WUBU_REWARD_OP_ADD;
    sample.target = 0u;
    WuBuRewardBreakdown rbd;
    check(wubu_reward_oracle(&rcfg, &sample, 0, &rbd) == 0 && isfinite(rbd.total),
          "GAP-0421 reward oracle singleton boundary");
    WuBuRewardCfg zero_cfg = rcfg;
    zero_cfg.n_values = 0;
    check(wubu_reward_oracle(&zero_cfg, &sample, 0, &rbd) != 0,
          "GAP-0421 reward oracle empty value-space boundary");
    check(wubu_reward_oracle(&rcfg, &sample, 2 * rcfg.n_values, &rbd) != 0,
          "GAP-0421 reward oracle capacity-limit action boundary");
    WuBuRewardCfg nan_cfg = rcfg;
    nan_cfg.w_arithmetic = NAN;
    check(wubu_reward_oracle(&nan_cfg, &sample, 0, &rbd) != 0,
          "GAP-0421 reward oracle non-finite finite guard boundary");
    check(wubu_reward_reference_value(&sample, rcfg.n_values) < rcfg.n_values,
          "GAP-0421 reward reference singleton boundary");
    check(wubu_reward_reference_value(&sample, 0) == 0,
          "GAP-0421 reward reference empty boundary");
}

int main(void) {
    test_mla();
    test_mtp();
    test_grpo();
    test_grpo_unseen_prompts();
    test_canvas();
    test_flex_boundary_evidence();
    printf("\n=== test_flex_train summary: %d checks, %d failed ===\n",
           g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}

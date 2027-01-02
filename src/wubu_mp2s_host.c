/* MP-2S host update, kept out of wubu_model.c so libwubu_gpu.a can link it. */
#include "wubu_model.h"
#include "wubu_mp2s.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static size_t mp2s_phys_layers(const WuBuConfig *cfg)
{
    return (cfg->share_every2 != 0u) ? (((size_t)cfg->n_layers + 1u) / 2u) : (size_t)cfg->n_layers;
}

static size_t muon_matrix_offset(const WuBuModel *m, size_t layer, int which)
{
    const size_t base = m->off_layers + layer * m->layer_stride;
    switch (which) {
        case 0: return base + m->lo_w_in;
        case 1: return base + m->lo_w_decay;
        case 2: return base + m->lo_w_out;
        case 3: return base + m->lo_w_gate;
        case 4: return base + m->lo_w_up;
        default: return base + m->lo_w_down;
    }
}

static double muon_width_scale(const WuBuModel *m, const WuBuMuonConfig *cfg)
{
    const uint32_t mup_w0 = cfg->mup_base_width;
    return (mup_w0 > 0u && m->cfg.d_model > 0u)
           ? ((double)mup_w0 / (double)m->cfg.d_model) : 1.0;
}

int wubu_model_mp2s_ensure(WuBuModel *m)
{
    if (!m) return -1;
    if (m->mp2s_ctx) return 0;
    const size_t L_phys = mp2s_phys_layers(&m->cfg);
    m->mp2s_ctx = wubu_mp2s_state_create(L_phys, m->cfg.d_model, m->cfg.d_ff);
    return m->mp2s_ctx ? 0 : -1;
}

/* Hand a loaded checkpoint to a different optimizer. The AdamW moments are
 * cleared unconditionally because the previous optimizer's segments never
 * updated them; Muon/MP-2S buffers are kept only when the target uses them.
 * A following optimizer step therefore starts from a clean, deterministic
 * state instead of stale momentum from the old optimizer. */
int wubu_model_convert_optimizer(WuBuModel *m, WuBuOptType opt_type)
{
    if (!m) return -1;
    if ((int)opt_type < (int)WUBU_OPT_ADAMW ||
        (int)opt_type > (int)WUBU_OPT_MP2S) {
        fprintf(stderr, "[WuBu] convert_optimizer: unsupported target optimizer %d\n",
                (int)opt_type);
        return -1;
    }
    const uint32_t target = (uint32_t)opt_type;
    if (target == m->cfg.opt_type) return 0;

    const bool target_uses_muon = (opt_type == WUBU_OPT_MUON ||
                                   opt_type == WUBU_OPT_RIEMANN_MUON);
    if (target_uses_muon && !m->opt_muon) {
        m->opt_muon = (float *)calloc(m->n_params, sizeof(float));
        if (!m->opt_muon) return -1;
    }

    if (m->opt_m) memset(m->opt_m, 0, m->n_params * sizeof(float));
    if (m->opt_v) memset(m->opt_v, 0, m->n_params * sizeof(float));

    if (target_uses_muon) {
        if (m->opt_muon) memset(m->opt_muon, 0, m->n_params * sizeof(float));
    } else if (m->opt_muon) {
        free(m->opt_muon);
        m->opt_muon = NULL;
    }

    /* MP-2S is also a design flag (cfg.mp2s) that composes with AdamW.
     * Changing the optimizer must not turn that design off or drop its state
     * while the flag stays on. */
    if (opt_type != WUBU_OPT_MP2S && m->cfg.mp2s == 0u && m->mp2s_ctx) {
        wubu_mp2s_state_destroy((WuBuMp2sState *)m->mp2s_ctx);
        m->mp2s_ctx = NULL;
    }

    m->cfg.opt_type = target;
    return 0;
}

/* Two-sided Kronecker MP-2S(p=1/2) 2D-matrix step: replaces the Muon-style
 * orthogonalized step for the six hidden matrices per layer while keeping the
 * same Muon LR / muP width-ratio schedule.  Raw X^T X and GY^T GY second
 * moments were captured by the forward/backward pass during the step. */
void wubu_model_mp2s_update(WuBuModel *m, const double *grad, double lr,
                            double clip_scale, double weight_decay,
                            const WuBuMuonConfig *cfg)
{
    if (!m || !grad || !cfg) return;
    if (wubu_model_mp2s_ensure(m) != 0) return;
    WuBuMp2sState *st = (WuBuMp2sState *)m->mp2s_ctx;
    WuBuMp2sCfg mcfg;
    wubu_mp2s_cfg_default(&mcfg);
    mcfg.c_rms = (m->cfg.mp2s_crms > 0.0f && isfinite((double)m->cfg.mp2s_crms))
                 ? (double)m->cfg.mp2s_crms : 0.45;
    mcfg.mu = (isfinite(cfg->muon_beta) && cfg->muon_beta >= 0.0 &&
               cfg->muon_beta < 1.0) ? cfg->muon_beta : 0.95;
    const size_t L_phys = mp2s_phys_layers(&m->cfg);
    const double mup_width_scale = muon_width_scale(m, cfg);
    const double lr_ratio = (cfg->lr_max > 0.0) ? (lr / cfg->lr_max) : 1.0;
    const double step_muon_lr = cfg->muon_lr * mup_width_scale * lr_ratio;
    const double wd = (isfinite(weight_decay) && weight_decay > 0.0) ? weight_decay : 0.0;
    for (size_t l = 0; l < L_phys; l++) {
        for (int k = 0; k < (int)WUBU_MP2S_N_MATS; k++) {
            size_t off = muon_matrix_offset(m, l, k);
            (void)wubu_mp2s_step(st, l, k, m->params + off, grad + off,
                                 clip_scale, step_muon_lr, wd, m->step, &mcfg);
        }
    }
}


WuBuMuonConfig wubu_muon_config_default(const WuBuConfig *cfg)
{
    WuBuMuonConfig c;
    memset(&c, 0, sizeof(c));
    if (!cfg) return c;
    c.muon_lr = (double)cfg->muon_lr;
    c.muon_beta = (double)cfg->muon_beta;
    c.ns_steps = (int)cfg->ns_steps;
    c.ns_a = (double)cfg->ns_a;
    c.ns_b = (double)cfg->ns_b;
    c.ns_c = (double)cfg->ns_c;
    c.mup_base_width = cfg->mup_base_width;
    return c;
}

WuBuMuonConfig wubu_muon_config_from_train(const WuBuConfig *cfg,
                                           const WuBuTrainConfig *tcfg)
{
    WuBuMuonConfig c = wubu_muon_config_default(cfg);
    if (!tcfg) return c;
    if (tcfg->muon_lr > 0.0) c.muon_lr = tcfg->muon_lr;
    if (tcfg->muon_beta >= 0.0 && tcfg->muon_beta < 1.0) c.muon_beta = tcfg->muon_beta;
    if (tcfg->ns_steps > 0) c.ns_steps = tcfg->ns_steps;
    if (tcfg->ns_a != 0.0) c.ns_a = tcfg->ns_a;
    if (tcfg->ns_b != 0.0) c.ns_b = tcfg->ns_b;
    if (tcfg->ns_c != 0.0) c.ns_c = tcfg->ns_c;
    c.muon_mom_warmup = tcfg->muon_mom_warmup;
    c.muon_rms_match = tcfg->muon_rms_match;
    c.muon_polar_express = tcfg->muon_polar_express;
    c.cautious_opt = tcfg->cautious_opt;
    c.normuon = tcfg->normuon;
    c.muon_gram_ns = tcfg->muon_gram_ns;
    c.muon_soft_alpha = tcfg->muon_soft_alpha;
    c.muon_aspect_scale = tcfg->muon_aspect_scale;
    c.lr_max = tcfg->lr_max;
    if (tcfg->mup_base_width > 0u) c.mup_base_width = tcfg->mup_base_width;
    return c;
}


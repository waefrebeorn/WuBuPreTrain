/*
 * wubu_physics_scale_layout.c -- Layout-aware whole-model tensor transfer.
 */
#include "wubu_physics_scale_internal.h"
#include "wubu_ball_ssm.h"
#include "wubu_curv_router.h"
#include "wubu_nest_rot.h"
#include "wubu_nest_desc.h"
#include "wubu_complex_block.h"
#include "wubu_tangent_flow.h"
#include <stdlib.h>
#include <string.h>

static size_t scale_mla_rope_dim(const WuBuConfig *cfg)
{
    if (!cfg || cfg->mla_rank == 0u) return 0u;
    uint32_t dh = (cfg->n_heads > 0u) ? (cfg->d_model / cfg->n_heads) : cfg->d_model;
    if (dh == 0u) dh = 1u;
    uint32_t rr = cfg->mla_rope_dim;
    if (rr == 0u) {
        rr = (cfg->mla_rank / 2u) & ~1u;
        if (rr < 2u) rr = 2u;
    }
    if (rr > dh) rr = dh;
    if ((rr & 1u) != 0u) rr &= ~1u;
    return (size_t)rr;
}

/* =====================================================================
 * Layout-aware whole-model tensor transfer
 * ===================================================================== */

void scale_copy_global_blocks(float *dst, const WuBuModel *dm,
                                     const float *src, const WuBuModel *sm)
{
    const size_t V = (size_t)dm->cfg.vocab_size;
    const size_t D = (size_t)dm->cfg.d_model;
    scale_copy_block(dst, dm->off_emb, src, sm->off_emb, V * D);
    if (dm->off_bigram_emb != SIZE_MAX && sm->off_bigram_emb != SIZE_MAX)
        scale_copy_block(dst, dm->off_bigram_emb, src, sm->off_bigram_emb, 1024u * D);
    if (dm->cfg.tie_embeddings == 0u) {
        if (dm->cfg.lm_rank > 0u && dm->off_lm_up != SIZE_MAX && dm->off_lm_dn != SIZE_MAX) {
            const size_t R = (size_t)dm->cfg.lm_rank;
            scale_copy_block(dst, dm->off_lm_up, src, sm->off_lm_up, R * D);
            scale_copy_block(dst, dm->off_lm_dn, src, sm->off_lm_dn, V * R);
        } else if (dm->off_lm_w != SIZE_MAX) {
            scale_copy_block(dst, dm->off_lm_w, src, sm->off_lm_w, V * D);
        }
    }
    scale_copy_block(dst, dm->off_ln_f, src, sm->off_ln_f, D);
    scale_copy_block(dst, dm->off_lm_b, src, sm->off_lm_b, V);
    if (dm->off_mobius_proj != SIZE_MAX && sm->off_mobius_proj != SIZE_MAX)
        scale_copy_block(dst, dm->off_mobius_proj, src, sm->off_mobius_proj, (size_t)dm->cfg.d_model);
    if (dm->off_geo_tau != SIZE_MAX && sm->off_geo_tau != SIZE_MAX)
        scale_copy_block(dst, dm->off_geo_tau, src, sm->off_geo_tau, 1u);
    if (dm->off_lorentz_mix != SIZE_MAX && sm->off_lorentz_mix != SIZE_MAX) {
        scale_copy_block(dst, dm->off_lorentz_mix, src, sm->off_lorentz_mix, 1u);
        scale_copy_block(dst, dm->off_lorentz_scale, src, sm->off_lorentz_scale, 1u);
    }
    scale_copy_block(dst, dm->off_flow_w, src, sm->off_flow_w, D * D);
    scale_copy_block(dst, dm->off_flow_b, src, sm->off_flow_b, D);
    scale_copy_block(dst, dm->off_flow_wt, src, sm->off_flow_wt, D);

    if (dm->off_loop_res_w != SIZE_MAX && sm->off_loop_res_w != SIZE_MAX) {
        size_t n = scale_min_size((size_t)dm->cfg.n_loops, (size_t)sm->cfg.n_loops);
        scale_copy_block(dst, dm->off_loop_res_w, src, sm->off_loop_res_w, n);
    }
    if (dm->cfg.mtp_steps > 1u && sm->cfg.mtp_steps > 1u) {
        size_t hd = scale_min_size((size_t)dm->cfg.mtp_steps, (size_t)sm->cfg.mtp_steps) - 1u;
        size_t stride = scale_min_size(dm->mtp_stride, sm->mtp_stride);
        scale_copy_block(dst, dm->off_mtp, src, sm->off_mtp, hd * stride);
    }
    if (dm->cfg.patch_size > 1u && sm->cfg.patch_size > 1u) {
        size_t plen = scale_min_size(scale_patch_block_len(dm), scale_patch_block_len(sm));
        scale_copy_block(dst, dm->off_patch_enc_w_in, src, sm->off_patch_enc_w_in, plen);
    }
    if (dm->off_ngram_emb != SIZE_MAX && sm->off_ngram_emb != SIZE_MAX) {
        size_t nb = scale_min_size((size_t)dm->cfg.ngram_buckets, (size_t)sm->cfg.ngram_buckets);
        scale_copy_block(dst, dm->off_ngram_emb, src, sm->off_ngram_emb, 3u * nb * D);
    }
    if (dm->off_lorentz_mix != SIZE_MAX && sm->off_lorentz_mix != SIZE_MAX) {
        scale_copy_block(dst, dm->off_lorentz_mix, src, sm->off_lorentz_mix, 1u);
        scale_copy_block(dst, dm->off_lorentz_scale, src, sm->off_lorentz_scale, 1u);
    }
    if (dm->off_flow_w != SIZE_MAX && sm->off_flow_w != SIZE_MAX) {
        scale_copy_block(dst, dm->off_flow_w, src, sm->off_flow_w, D * D);
        scale_copy_block(dst, dm->off_flow_b, src, sm->off_flow_b, D);
        scale_copy_block(dst, dm->off_flow_wt, src, sm->off_flow_wt, D);
    }
    /* Radial tower sits after the ball-flow block. A rebuilt model otherwise
     * keeps its fresh initialization and the growth morphism changes logits. */
    if (dm->off_radial_proj != SIZE_MAX && sm->off_radial_proj != SIZE_MAX) {
        uint32_t rl_d = dm->cfg.radial_tower_levels ? dm->cfg.radial_tower_levels : 4u;
        uint32_t rl_s = sm->cfg.radial_tower_levels ? sm->cfg.radial_tower_levels : 4u;
        size_t rl = rl_d < rl_s ? rl_d : rl_s;
        scale_copy_block(dst, dm->off_radial_proj, src, sm->off_radial_proj, D * rl);
    }
    if (dm->off_radial_pos != SIZE_MAX && sm->off_radial_pos != SIZE_MAX) {
        uint32_t rl_d = dm->cfg.radial_tower_levels ? dm->cfg.radial_tower_levels : 4u;
        uint32_t rl_s = sm->cfg.radial_tower_levels ? sm->cfg.radial_tower_levels : 4u;
        size_t rl = rl_d < rl_s ? rl_d : rl_s;
        size_t cd = dm->cfg.ctx_len > 0u ? (size_t)dm->cfg.ctx_len : 1u;
        size_t cs = sm->cfg.ctx_len > 0u ? (size_t)sm->cfg.ctx_len : 1u;
        size_t c = cd < cs ? cd : cs;
        scale_copy_block(dst, dm->off_radial_pos, src, sm->off_radial_pos, c * rl);
    }
}

static void scale_copy_ffn(float *dst, const WuBuModel *dm,
                           const float *src, const WuBuModel *sm,
                           const ScaleFfnPlan *plan)
{
    const size_t D = (size_t)dm->cfg.d_model;
    const uint32_t F0 = sm->cfg.d_ff;
    const uint32_t F1 = (plan && plan->mode == 1) ? plan->new_F
                       : (plan && plan->mode == 2) ? plan->new_F : F0;
    float *dg = dst + dm->lo_w_gate;
    float *du = dst + dm->lo_w_up;
    float *dd = dst + dm->lo_w_down;
    const float *sg = src + sm->lo_w_gate;
    const float *su = src + sm->lo_w_up;
    const float *sd = src + sm->lo_w_down;

    if (F0 == F1) {
        scale_copy_block(dst, dm->lo_w_gate, src, sm->lo_w_gate, (size_t)F0 * D);
        scale_copy_block(dst, dm->lo_w_up, src, sm->lo_w_up, (size_t)F0 * D);
        scale_copy_block(dst, dm->lo_w_down, src, sm->lo_w_down, D * (size_t)F0);
        return;
    }
    const uint32_t moe_e = (sm->cfg.curv_moe_experts > 1u &&
                            dm->cfg.curv_moe_experts == sm->cfg.curv_moe_experts &&
                            sm->lo_moe_proto != SIZE_MAX && dm->lo_moe_proto != SIZE_MAX &&
                            (F0 % sm->cfg.curv_moe_experts) == 0u &&
                            (F1 % sm->cfg.curv_moe_experts) == 0u)
                         ? sm->cfg.curv_moe_experts : 1u;
    if (F1 > F0) {
        /* Curvature-MoE experts each own a contiguous slice of the FFN width
         * (F/E rows of gate/up, a D x F/E block of down). Grow each expert's
         * slice in place so the expert boundaries stay put; a dense FFN is the
         * E == 1 special case. */
        uint32_t E = 1u;
        if (sm->cfg.curv_moe_experts > 1u && dm->cfg.curv_moe_experts > 1u) {
            E = sm->cfg.curv_moe_experts;
            if ((F0 % E) != 0u || (F1 % E) != 0u) E = 1u;
        }
        const size_t h0 = (size_t)(F0 / E);
        const size_t h1 = (size_t)(F1 / E);
        uint32_t fill_i = 0;
        for (uint32_t e = 0; e < E; e++) {
            const size_t sg_off = (size_t)e * h0 * D;
            const size_t dg_off = (size_t)e * h1 * D;
            memcpy(dg + dg_off, sg + sg_off, h0 * D * sizeof(float));
            memcpy(du + dg_off, su + sg_off, h0 * D * sizeof(float));
            for (size_t k = h0; k < h1; k++) {
                const float *fg = (plan && plan->fill_gate)
                                ? plan->fill_gate + (size_t)fill_i * D : NULL;
                const float *fu = (plan && plan->fill_up)
                                ? plan->fill_up + (size_t)fill_i * D : NULL;
                if (fg) memcpy(dg + dg_off + k * D, fg, D * sizeof(float));
                else memset(dg + dg_off + k * D, 0, D * sizeof(float));
                if (fu) memcpy(du + dg_off + k * D, fu, D * sizeof(float));
                else memset(du + dg_off + k * D, 0, D * sizeof(float));
                fill_i++;
            }
            const size_t sd_off = (size_t)e * D * h0;
            const size_t dd_off = (size_t)e * D * h1;
            for (size_t d = 0; d < D; d++) {
                memcpy(dd + dd_off + d * h1, sd + sd_off + d * h0, h0 * sizeof(float));
                memset(dd + dd_off + d * h1 + h0, 0, (h1 - h0) * sizeof(float));
            }
        }
        return;
    }
    /* Fold (F1 < F0): keep basis rows, redistribute removed output columns. */
    {
        const uint32_t E = moe_e;
        if (E > 1u && (F0 % E) == 0u && (F1 % E) == 0u && plan && plan->keep) {
            const uint32_t fe0 = F0 / E;
            const uint32_t fe1 = F1 / E;
            uint32_t *seen = (uint32_t *)calloc((size_t)E, sizeof(uint32_t));
            uint32_t *counts = (uint32_t *)calloc((size_t)E, sizeof(uint32_t));
            bool balanced = (seen && counts);
            for (uint32_t k = 0; k < F1 && balanced; k++) {
                uint32_t s = plan->keep[k];
                uint32_t e = s / fe0;
                if (e >= E || counts[e] >= fe1) { balanced = false; break; }
                counts[e]++;
            }
            for (uint32_t e = 0; e < E && balanced; e++) {
                if (counts[e] != fe1) balanced = false;
            }
            free(counts);
            if (balanced) {
                for (size_t d = 0; d < D; d++)
                    memset(dd + d * (size_t)F1, 0, (size_t)F1 * sizeof(float));
                for (uint32_t k = 0; k < F1; k++) {
                    uint32_t s = plan->keep[k];
                    uint32_t e = s / fe0;
                    uint32_t pos = seen[e]++;
                    const uint32_t out_k = e * fe1 + pos;
                    memcpy(dg + (size_t)out_k * D, sg + (size_t)s * D, D * sizeof(float));
                    memcpy(du + (size_t)out_k * D, su + (size_t)s * D, D * sizeof(float));
                    for (size_t d = 0; d < D; d++) {
                        double v = (double)sd[d * F0 + s];
                        if (plan->coef) {
                            for (uint32_t r = 0; r < plan->n_removed; r++) {
                                double c = plan->coef[(size_t)r * F1 + k];
                                if (c != 0.0) v += c * (double)sd[d * F0 + plan->rem[r]];
                            }
                        }
                        dd[d * F1 + out_k] = (float)v;
                    }
                }
                free(seen);
                return;
            }
            free(seen);
        }
    }
    for (uint32_t k = 0; k < F1; k++) {
        uint32_t s = (plan && plan->keep) ? plan->keep[k] : k;
        memcpy(dg + (size_t)k * D, sg + (size_t)s * D, D * sizeof(float));
        memcpy(du + (size_t)k * D, su + (size_t)s * D, D * sizeof(float));
    }
    if (moe_e > 1u) {
        const uint32_t Fe0 = F0 / moe_e, Fe1 = F1 / moe_e;
        for (uint32_t e = 0; e < moe_e; e++) {
            const size_t dblk = (size_t)e * D * Fe1;
            const size_t sblk = (size_t)e * D * Fe0;
            for (size_t d = 0; d < D; d++) {
                for (uint32_t kk = 0; kk < Fe1; kk++) {
                    uint32_t s = (plan && plan->keep)
                               ? plan->keep[(size_t)e * Fe1 + kk]
                               : (e * Fe0 + kk);
                    uint32_t local = (s >= e * Fe0 && s < (e + 1u) * Fe0)
                                   ? (s - e * Fe0) : 0u;
                    dd[dblk + d * Fe1 + kk] = sd[sblk + d * Fe0 + local];
                }
            }
        }
        return;
    }
    for (size_t d = 0; d < D; d++) {
        for (uint32_t k = 0; k < F1; k++) {
            uint32_t s = (plan && plan->keep) ? plan->keep[k] : k;
            double v = (double)sd[d * F0 + s];
            if (plan && plan->coef) {
                for (uint32_t r = 0; r < plan->n_removed; r++) {
                    double c = plan->coef[(size_t)r * F1 + k];
                    if (c != 0.0) v += c * (double)sd[d * F0 + plan->rem[r]];
                }
            }
            dd[d * F1 + k] = (float)v;
        }
    }
}

void scale_copy_layer(float *dst, const WuBuModel *dm,
                             const float *src, const WuBuModel *sm,
                             size_t l_dst, size_t l_src,
                             const ScaleFfnPlan *plan)
{
    const size_t D = (size_t)dm->cfg.d_model;
    const size_t H = (size_t)dm->cfg.n_heads;
    const size_t db = dm->off_layers + l_dst * dm->layer_stride;
    const size_t sb = sm->off_layers + l_src * sm->layer_stride;
    float *dl = dst + db;
    const float *sl = src + sb;

    /* Prefix through ln2 (offsets depend only on D, so shapes match). */
    scale_copy_block(dl, 0, sl, 0, sm->lo_w_gate);
    scale_copy_ffn(dl, dm, sl, sm, plan);

    #define COPY_LAYER_FIELD(field, count) do { \
        if (dm->field != SIZE_MAX && sm->field != SIZE_MAX) \
            scale_copy_block(dl, dm->field, sl, sm->field, (count)); \
    } while (0)

    if (dm->cfg.attn_window > 0u) {
        COPY_LAYER_FIELD(lo_ln_attn, D);
        COPY_LAYER_FIELD(lo_w_q, D * D);
        COPY_LAYER_FIELD(lo_w_k, D * D);
        COPY_LAYER_FIELD(lo_w_v, D * D);
        COPY_LAYER_FIELD(lo_w_o, D * D);
        COPY_LAYER_FIELD(lo_alpha_c_attn, 1u);
        COPY_LAYER_FIELD(lo_log_beta_attn, H);
        if (dm->cfg.attn_qk_norm != 0u) COPY_LAYER_FIELD(lo_qk_scale_attn, H);
        if (dm->cfg.attn_diff != 0u && (dm->cfg.n_heads % 2u) == 0u)
            COPY_LAYER_FIELD(lo_diff_lambda_attn, H / 2u);
        if (dm->cfg.attn_mix_gate != 0u) COPY_LAYER_FIELD(lo_attn_mix_logit, 1u);
        if (dm->cfg.mla_rank > 0u) {
            const size_t R = (size_t)dm->cfg.mla_rank;
            const size_t RR = scale_mla_rope_dim(&dm->cfg);
            COPY_LAYER_FIELD(lo_mla_w_dkv, R * D);
            COPY_LAYER_FIELD(lo_mla_w_uk, D * R);
            COPY_LAYER_FIELD(lo_mla_w_uv, D * R);
            COPY_LAYER_FIELD(lo_mla_w_kr, RR * D);
        }
    }
    if (dm->cfg.delta_mem != 0u) {
        const size_t DR = H * scale_delta_rank(&dm->cfg);
        COPY_LAYER_FIELD(lo_delta_wk, DR * D);
        COPY_LAYER_FIELD(lo_delta_wq, DR * D);
        COPY_LAYER_FIELD(lo_delta_wv, DR * D);
        COPY_LAYER_FIELD(lo_delta_wa, H * D);
        COPY_LAYER_FIELD(lo_delta_ba, H);
        COPY_LAYER_FIELD(lo_delta_wb, H * D);
        COPY_LAYER_FIELD(lo_delta_bb, H);
        COPY_LAYER_FIELD(lo_delta_wo, D * DR);
        if (dm->cfg.delta_decoupled_gates != 0u) COPY_LAYER_FIELD(lo_delta_be, H);
    }
    if (dm->cfg.ssm_mask != 0u) {
        COPY_LAYER_FIELD(lo_ssm_contraction_w, D);
        COPY_LAYER_FIELD(lo_ssm_contraction_b, D);
        COPY_LAYER_FIELD(lo_ssm_decay_w, D);
        COPY_LAYER_FIELD(lo_ssm_decay_b, D);
        COPY_LAYER_FIELD(lo_ssm_gate_w, D);
        COPY_LAYER_FIELD(lo_ssm_gate_b, D);
        COPY_LAYER_FIELD(lo_ssm_in_w, D);
        COPY_LAYER_FIELD(lo_ssm_in_b, D);
        if (dm->cfg.nested_balls > 1u) {
            uint32_t nb = dm->cfg.nested_balls;
            if (nb > WUBU_BALL_SSM_MAX_NESTED) nb = WUBU_BALL_SSM_MAX_NESTED;
            COPY_LAYER_FIELD(lo_ssm_nested_curv, nb);
            COPY_LAYER_FIELD(lo_ssm_nested_gate, nb);
        }
    }
    if (dm->cfg.curv_router != 0u && dm->lo_curv_router != SIZE_MAX) {
        size_t rpad = wubu_curv_router_pad_rows(D);
        if (rpad < 1u) rpad = 1u;
        COPY_LAYER_FIELD(lo_curv_router, rpad * D);
    }
    if (dm->cfg.curv_moe_experts > 0u) {
        const size_t E = (size_t)dm->cfg.curv_moe_experts;
        COPY_LAYER_FIELD(lo_moe_proto, E * D);
        COPY_LAYER_FIELD(lo_moe_curv, E);
    }
    if (dm->cfg.nest_transition != 0u)
        COPY_LAYER_FIELD(lo_nest_rot, wubu_nest_rot_param_count((int)D));
    if (dm->cfg.per_head_curv != 0u) COPY_LAYER_FIELD(lo_alpha_c_heads, H);
    if (dm->cfg.adaptive_tangent_beta != 0u) COPY_LAYER_FIELD(lo_tangent_beta_raw, 1u);
    if (dm->cfg.head_gate != 0u) {
        COPY_LAYER_FIELD(lo_w_hgate, H * D);
        COPY_LAYER_FIELD(lo_b_hgate, H);
    }
    if (dm->cfg.value_res != 0u) COPY_LAYER_FIELD(lo_vres_alpha, 1u);
    if (dm->cfg.fmatrix_mix != 0u) COPY_LAYER_FIELD(lo_fmatrix_gate, 1u);
    if (dm->cfg.res_scale != 0u) {
        COPY_LAYER_FIELD(lo_res_ssm, D);
        COPY_LAYER_FIELD(lo_res_ffn, D);
    }
    if (dm->lo_ssm_contraction_w != SIZE_MAX && sm->lo_ssm_contraction_w != SIZE_MAX) {
        COPY_LAYER_FIELD(lo_ssm_contraction_w, D);
        COPY_LAYER_FIELD(lo_ssm_contraction_b, D);
        COPY_LAYER_FIELD(lo_ssm_decay_w, D);
        COPY_LAYER_FIELD(lo_ssm_decay_b, D);
        COPY_LAYER_FIELD(lo_ssm_gate_w, D);
        COPY_LAYER_FIELD(lo_ssm_gate_b, D);
        COPY_LAYER_FIELD(lo_ssm_in_w, D);
        COPY_LAYER_FIELD(lo_ssm_in_b, D);
        if (dm->lo_ssm_nested_curv != SIZE_MAX && sm->lo_ssm_nested_curv != SIZE_MAX) {
            uint32_t nb = dm->cfg.nested_balls;
            if (nb > WUBU_BALL_SSM_MAX_NESTED) nb = WUBU_BALL_SSM_MAX_NESTED;
            COPY_LAYER_FIELD(lo_ssm_nested_curv, nb);
            COPY_LAYER_FIELD(lo_ssm_nested_gate, nb);
        }
    }
    if (dm->lo_curv_router != SIZE_MAX && sm->lo_curv_router != SIZE_MAX) {
        size_t rpad = wubu_curv_router_pad_rows(D);
        if (rpad < 1u) rpad = 1u;
        COPY_LAYER_FIELD(lo_curv_router, rpad * D);
    }
    if (dm->lo_moe_proto != SIZE_MAX && sm->lo_moe_proto != SIZE_MAX) {
        const size_t E = (size_t)dm->cfg.curv_moe_experts;
        COPY_LAYER_FIELD(lo_moe_proto, E * D);
        COPY_LAYER_FIELD(lo_moe_curv, E);
    }
    if (dm->lo_nest_rot != SIZE_MAX && sm->lo_nest_rot != SIZE_MAX) {
        COPY_LAYER_FIELD(lo_nest_rot, wubu_nest_rot_param_count((int)D));
    }
    if (dm->lo_nest_desc != SIZE_MAX && sm->lo_nest_desc != SIZE_MAX)
        COPY_LAYER_FIELD(lo_nest_desc, wubu_nest_desc_param_count((int)D));
    if (dm->lo_complex_q != SIZE_MAX && sm->lo_complex_q != SIZE_MAX)
        COPY_LAYER_FIELD(lo_complex_q, wubu_complex_block_weight_count(D, D));
    if (dm->lo_shell_gate_w != SIZE_MAX && sm->lo_shell_gate_w != SIZE_MAX)
        scale_copy_block(dl, dm->lo_shell_gate_w, sl, sm->lo_shell_gate_w, H);

    /* All-on per-layer blocks (geometry/token routing, MoE, SSM, nest rotation). */
    if (dm->lo_curv_router != SIZE_MAX && sm->lo_curv_router != SIZE_MAX)
        scale_copy_block(dl, dm->lo_curv_router, sl, sm->lo_curv_router,
                         wubu_curv_router_pad_rows(D) * D);
    if (dm->lo_moe_proto != SIZE_MAX && sm->lo_moe_proto != SIZE_MAX) {
        size_t e_min = scale_min_size((size_t)dm->cfg.curv_moe_experts,
                                      (size_t)sm->cfg.curv_moe_experts);
        if (e_min > 0u) {
            scale_copy_block(dl, dm->lo_moe_proto, sl, sm->lo_moe_proto, e_min * D);
            scale_copy_block(dl, dm->lo_moe_curv, sl, sm->lo_moe_curv, e_min);
        }
    }
    if (dm->lo_ssm_contraction_w != SIZE_MAX && sm->lo_ssm_contraction_w != SIZE_MAX) {
        COPY_LAYER_FIELD(lo_ssm_contraction_w, D);
        COPY_LAYER_FIELD(lo_ssm_contraction_b, D);
        COPY_LAYER_FIELD(lo_ssm_decay_w, D);
        COPY_LAYER_FIELD(lo_ssm_decay_b, D);
        COPY_LAYER_FIELD(lo_ssm_gate_w, D);
        COPY_LAYER_FIELD(lo_ssm_gate_b, D);
        COPY_LAYER_FIELD(lo_ssm_in_w, D);
        COPY_LAYER_FIELD(lo_ssm_in_b, D);
        if (dm->lo_ssm_nested_curv != SIZE_MAX && sm->lo_ssm_nested_curv != SIZE_MAX) {
            size_t nb_d = (size_t)dm->cfg.nested_balls;
            size_t nb_s = (size_t)sm->cfg.nested_balls;
            if (nb_d > WUBU_BALL_SSM_MAX_NESTED) nb_d = WUBU_BALL_SSM_MAX_NESTED;
            if (nb_s > WUBU_BALL_SSM_MAX_NESTED) nb_s = WUBU_BALL_SSM_MAX_NESTED;
            size_t n = scale_min_size(nb_d, nb_s);
            scale_copy_block(dl, dm->lo_ssm_nested_curv, sl, sm->lo_ssm_nested_curv, n);
            scale_copy_block(dl, dm->lo_ssm_nested_gate, sl, sm->lo_ssm_nested_gate, n);
        }
    }
    if (dm->lo_nest_rot != SIZE_MAX && sm->lo_nest_rot != SIZE_MAX)
        scale_copy_block(dl, dm->lo_nest_rot, sl, sm->lo_nest_rot,
                         wubu_nest_rot_param_count((int)D));
    if (dm->lo_tangent_flow != SIZE_MAX && sm->lo_tangent_flow != SIZE_MAX) {
        size_t rd = dm->cfg.tangent_flow_rank ? (size_t)dm->cfg.tangent_flow_rank : 8u;
        size_t rs = sm->cfg.tangent_flow_rank ? (size_t)sm->cfg.tangent_flow_rank : 8u;
        if (rd > D) rd = D;
        if (rs > D) rs = D;
        size_t r = rd < rs ? rd : rs;
        if (r < 1u) r = 1u;
        scale_copy_block(dl, dm->lo_tangent_flow, sl, sm->lo_tangent_flow,
                         wubu_tangent_flow_param_count((int)D, (int)r));
    }
    if (dm->lo_mla_w_dkv != SIZE_MAX && sm->lo_mla_w_dkv != SIZE_MAX) {
        const size_t R = (size_t)dm->cfg.mla_rank;
        const size_t RR = (size_t)scale_mla_rope_dim(&dm->cfg);
        COPY_LAYER_FIELD(lo_mla_w_dkv, R * D);
        COPY_LAYER_FIELD(lo_mla_w_uk, D * R);
        COPY_LAYER_FIELD(lo_mla_w_uv, D * R);
        COPY_LAYER_FIELD(lo_mla_w_kr, RR * D);
    }
    if (dm->lo_complex_q != SIZE_MAX && sm->lo_complex_q != SIZE_MAX)
        COPY_LAYER_FIELD(lo_complex_q, wubu_complex_block_weight_count(D, D));

    #undef COPY_LAYER_FIELD
}

void scale_copy_model_arrays(float *dst, const WuBuModel *dm,
                                    const float *src, const WuBuModel *sm,
                                    const uint32_t *layer_map, size_t n_dst_layers,
                                    const ScaleFfnPlan *plan)
{
    scale_copy_global_blocks(dst, dm, src, sm);
    for (size_t l = 0; l < n_dst_layers; l++) {
        size_t ls = layer_map ? (size_t)layer_map[l] : l;
        scale_copy_layer(dst, dm, src, sm, l, ls, plan);
    }
}

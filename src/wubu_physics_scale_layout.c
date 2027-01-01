/*
 * wubu_physics_scale_layout.c -- Layout-aware whole-model tensor transfer.
 */
#include "wubu_physics_scale_internal.h"
#include <string.h>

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
    if (dm->off_geo_tau != SIZE_MAX && sm->off_geo_tau != SIZE_MAX)
        scale_copy_block(dst, dm->off_geo_tau, src, sm->off_geo_tau, 1u);
    if (dm->off_lorentz_mix != SIZE_MAX && sm->off_lorentz_mix != SIZE_MAX) {
        scale_copy_block(dst, dm->off_lorentz_mix, src, sm->off_lorentz_mix, 1u);
        scale_copy_block(dst, dm->off_lorentz_scale, src, sm->off_lorentz_scale, 1u);
    }
    if (dm->off_flow_w != SIZE_MAX && sm->off_flow_w != SIZE_MAX) {
        scale_copy_block(dst, dm->off_flow_w, src, sm->off_flow_w, D * D);
        scale_copy_block(dst, dm->off_flow_b, src, sm->off_flow_b, D);
        scale_copy_block(dst, dm->off_flow_wt, src, sm->off_flow_wt, D);
    }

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
    /* A mixed-curvature MoE reads the FFN as E contiguous expert slices of
     * width F/E, so growth/shrink has to preserve each expert's slice instead
     * of treating the whole F rows as one block.  E == 1 reproduces the dense
     * row-major mapping exactly. */
    const uint32_t E = (dm->cfg.curv_moe_experts > 0u) ? dm->cfg.curv_moe_experts : 1u;
    const uint32_t Fe0 = F0 / E;
    const uint32_t Fe1 = F1 / E;
    if (Fe0 == 0u || Fe1 == 0u) return;
    if (F1 > F0) {
        const uint32_t add = Fe1 - Fe0;
        for (uint32_t e = 0; e < E; e++) {
            const size_t sb = (size_t)e * Fe0;
            const size_t db = (size_t)e * Fe1;
            for (uint32_t i = 0; i < Fe0; i++) {
                memcpy(dg + (db + i) * D, sg + (sb + i) * D, D * sizeof(float));
                memcpy(du + (db + i) * D, su + (sb + i) * D, D * sizeof(float));
            }
            for (uint32_t i = 0; i < add; i++) {
                const float *fg = (plan && plan->fill_gate)
                                ? plan->fill_gate + ((size_t)e * add + i) * D : NULL;
                const float *fu = (plan && plan->fill_up)
                                ? plan->fill_up + ((size_t)e * add + i) * D : NULL;
                if (fg) memcpy(dg + (db + Fe0 + i) * D, fg, D * sizeof(float));
                else memset(dg + (db + Fe0 + i) * D, 0, D * sizeof(float));
                if (fu) memcpy(du + (db + Fe0 + i) * D, fu, D * sizeof(float));
                else memset(du + (db + Fe0 + i) * D, 0, D * sizeof(float));
            }
            for (size_t d = 0; d < D; d++) {
                float *rowd = dd + ((size_t)e * D + d) * Fe1;
                const float *rows = sd + ((size_t)e * D + d) * Fe0;
                memcpy(rowd, rows, (size_t)Fe0 * sizeof(float));
                memset(rowd + Fe0, 0, (size_t)add * sizeof(float));
            }
        }
        return;
    }
    /* Fold (F1 < F0): keep basis rows, redistribute removed output columns. */
    for (uint32_t e = 0; e < E; e++) {
        const size_t sb = (size_t)e * Fe0;
        const size_t db = (size_t)e * Fe1;
        for (uint32_t k = 0; k < Fe1; k++) {
            uint32_t s = (plan && plan->keep) ? plan->keep[db + k] : (uint32_t)(db + k);
            if (s < sb || s >= sb + Fe0) s = (uint32_t)(sb + (k % Fe0));
            memcpy(dg + (db + k) * D, sg + (size_t)s * D, D * sizeof(float));
            memcpy(du + (db + k) * D, su + (size_t)s * D, D * sizeof(float));
        }
        for (size_t d = 0; d < D; d++) {
            for (uint32_t k = 0; k < Fe1; k++) {
                uint32_t s = (plan && plan->keep) ? plan->keep[db + k] : (uint32_t)(db + k);
                if (s < sb || s >= sb + Fe0) s = (uint32_t)(sb + (k % Fe0));
                double v = (double)sd[((size_t)e * D + d) * Fe0 + (s - sb)];
                if (plan && plan->coef) {
                    for (uint32_t r = 0; r < plan->n_removed; r++) {
                        double c = plan->coef[(size_t)r * F1 + (db + k)];
                        if (c != 0.0 && plan->rem[r] >= sb && plan->rem[r] < sb + Fe0)
                            v += c * (double)sd[((size_t)e * D + d) * Fe0 + (plan->rem[r] - sb)];
                    }
                }
                dd[((size_t)e * D + d) * Fe1 + k] = (float)v;
            }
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

    /* Every block after the FFN depends only on D/H (never on F) and keeps
     * its relative order in both layouts, so the whole tail can be moved in
     * one copy.  This keeps all-on design blocks (SSM, curvature router/MoE,
     * SO(d) nest rotation) function-preserving across FFN growth/shrink. */
    {
        const size_t sm_tail_off = sm->lo_w_down + (size_t)sm->cfg.d_ff * D;
        const size_t dm_tail_off = dm->lo_w_down + (size_t)dm->cfg.d_ff * D;
        if (sm->layer_stride >= sm_tail_off && dm->layer_stride >= dm_tail_off) {
            const size_t sm_tail = sm->layer_stride - sm_tail_off;
            const size_t dm_tail = dm->layer_stride - dm_tail_off;
            if (sm_tail > 0u && sm_tail == dm_tail)
                memcpy(dl + dm_tail_off, sl + sm_tail_off, dm_tail * sizeof(float));
        }
    }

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
    if (dm->cfg.per_head_curv != 0u) COPY_LAYER_FIELD(lo_alpha_c_heads, H);
    if (dm->cfg.adaptive_tangent_beta != 0u) COPY_LAYER_FIELD(lo_tangent_beta_raw, 1u);
    if (dm->cfg.head_gate != 0u) {
        COPY_LAYER_FIELD(lo_w_hgate, H * D);
        COPY_LAYER_FIELD(lo_b_hgate, H);
    }
    if (dm->cfg.value_res != 0u) COPY_LAYER_FIELD(lo_vres_alpha, 1u);
    if (dm->cfg.res_scale != 0u) {
        COPY_LAYER_FIELD(lo_res_ssm, D);
        COPY_LAYER_FIELD(lo_res_ffn, D);
    }
    if (dm->lo_shell_gate_w != SIZE_MAX && sm->lo_shell_gate_w != SIZE_MAX)
        scale_copy_block(dl, dm->lo_shell_gate_w, sl, sm->lo_shell_gate_w, H);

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

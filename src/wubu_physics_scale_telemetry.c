/*
 * wubu_physics_scale_telemetry.c -- Live physics telemetry, RSS and JSON export.
 */
#include "wubu_json_util.h"
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

/* =====================================================================
 * Live physics telemetry
 * ===================================================================== */

void wubu_physics_tracker_init(WuBuPhysicsTracker *tracker)
{
    if (!tracker) return;
    memset(tracker, 0, sizeof(*tracker));
}

static double scale_shell_redundancy(const WuBuModel *m)
{
    if (!m || m->cfg.n_layers < 2u) return 0.0;
    double mn = 1e300, mx = 0.0;
    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        double e = scale_layer_residual_energy(m, l);
        if (e < mn) mn = e;
        if (e > mx) mx = e;
    }
    if (mx <= 1e-18) return 0.0;
    return scale_clamp_d(1.0 - mn / mx, 0.0, 1.0);
}

int wubu_physics_telemetry(const WuBuModel *m,
                           const uint8_t *data, size_t data_len,
                           size_t max_bytes, size_t grad_bytes,
                           WuBuPhysicsTracker *tracker,
                           WuBuPhysicsTelemetry *out)
{
    if (!m || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->n_params = m->n_params;

    const size_t D = (size_t)m->cfg.d_model;
    double *cov = (double *)calloc(D * D, sizeof(double));
    if (!cov) return -2;

    double entropy_sum = 0.0, max_bn2 = 0.0;
    size_t n_tok = 0u;
    if (data && data_len > 0u) {
        size_t n = scale_min_size(data_len, max_bytes ? max_bytes : data_len);
        WuBuState st;
        if (wubu_state_init(&st, &m->cfg) != 0) { free(cov); return -3; }
        float logits[256];
        for (size_t t = 0; t < n; t++) {
            wubu_step_token(m, &st, data[t], logits);
            entropy_sum += wubu_logits_entropy(logits);
            const float *h = st.last_hidden;
            if (h) {
                for (size_t i = 0; i < D; i++) {
                    double hi = (double)h[i];
                    for (size_t j = 0; j < D; j++) cov[i * D + j] += hi * (double)h[j];
                }
            }
            n_tok++;
        }
        wubu_state_free(&st);
        if (n_tok > 0u) {
            for (size_t i = 0; i < D * D; i++) cov[i] /= (double)n_tok;
        }
    }
    double tr = 0.0, tr2 = 0.0;
    for (size_t i = 0; i < D; i++) tr += cov[i * D + i];
    for (size_t i = 0; i < D * D; i++) tr2 += cov[i] * cov[i];
    double pr = (tr2 > 1e-18) ? (tr * tr / tr2) : 0.0;
    if (pr > (double)D) pr = (double)D;
    if (pr < 0.0) pr = 0.0;
    free(cov);

    out->effective_rank = pr;
    out->effective_rank_fraction = (D > 0u) ? pr / (double)D : 0.0;
    out->null_space_ratio = scale_clamp_d(1.0 - out->effective_rank_fraction, 0.0, 1.0);
    out->entropy = (n_tok > 0u) ? entropy_sum / (double)n_tok : 0.0;
    out->max_bn2 = max_bn2;
    out->shell_redundancy = scale_shell_redundancy(m);

    /* Empirical Fisher-Rao trace from a live gradient probe. */
    if (data && data_len >= 2u && grad_bytes >= 2u && m->n_params > 0u) {
        size_t gn = scale_min_size(data_len - 1u, grad_bytes);
        double *grad = (double *)calloc(m->n_params, sizeof(double));
        if (grad) {
            double fb_bn2 = 0.0;
            (void)wubu_seq_forward_backward(m, data, gn, grad, &fb_bn2);
            double sq = 0.0;
            for (size_t i = 0; i < m->n_params; i++) sq += grad[i] * grad[i];
            out->fisher_rao_trace = sq / (double)m->n_params;
            if (fb_bn2 > out->max_bn2) out->max_bn2 = fb_bn2;
            free(grad);
        }
    }

    /* Held-out BPC probe. */
    if (data && data_len > (size_t)m->cfg.ctx_len + 1u) {
        double bpc = 0.0, bn2 = 0.0;
        if (wubu_scale_eval_bpc(m, data, scale_min_size(data_len, (size_t)m->cfg.ctx_len * 8u + 2u),
                                &bpc, &bn2) == 0) {
            out->bpc = bpc;
            if (bn2 > out->max_bn2) out->max_bn2 = bn2;
        }
    }

    /* Live velocity and slope from the tracker. */
    uint32_t nl = m->cfg.n_layers;
    if (tracker) {
        double dt = 1.0;
        if (tracker->has_prev) {
            if (m->step > tracker->prev_step) dt = (double)(m->step - tracker->prev_step);
            double vel = 0.0;
            uint32_t ncmp = scale_min_size(tracker->n_curv, nl);
            for (uint32_t l = 0; l < ncmp; l++) {
                double c = wubu_layer_curvature(m, l);
                double d = fabs(c - tracker->prev_curv[l]) / dt;
                if (d > vel) vel = d;
            }
            out->curvature_velocity = vel;
            out->bpc_slope = (out->bpc - tracker->prev_bpc) / dt;
        }
        tracker->has_prev = true;
        tracker->prev_bpc = out->bpc;
        tracker->prev_step = m->step;
        tracker->n_curv = nl;
        for (uint32_t l = 0; l < nl && l < WUBU_MODEL_MAX_LAYERS; l++)
            tracker->prev_curv[l] = wubu_layer_curvature(m, l);
    }

    double Lphys = (double)((m->cfg.share_every2 != 0u)
                          ? ((m->cfg.n_layers + 1u) / 2u) : m->cfg.n_layers);
    double loops = (double)((m->cfg.n_loops > 0u) ? m->cfg.n_loops : 1u);
    out->d_int = out->effective_rank;
    out->m_anc = Lphys * loops;
    out->effective_capacity = out->d_int * out->m_anc;
    return 0;
}
size_t wubu_process_peak_rss_bytes(void)
{
#if defined(__unix__) || defined(__APPLE__)
    struct rusage ru;
    memset(&ru, 0, sizeof(ru));
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
#if defined(__APPLE__)
        return (size_t)ru.ru_maxrss;
#else
        return (size_t)ru.ru_maxrss * 1024u;
#endif
    }
#endif
    return 0u;
}

int wubu_scale_write_json(const char *path, const char *mode,
                          const WuBuScaleSummary *summary,
                          const WuBuScaleEvent *events, size_t n_events)
{
    if (!path || !path[0] || !summary) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -2;
    const char *mstr = (mode && mode[0]) ? mode : "off";
    fprintf(fp, "{\n");
    fprintf(fp, "  \"schema\": \"wubu.physics_scale.live/1\",\n");
    fprintf(fp, "  \"mode\": ");
    wubu_json_write_quoted(fp, mstr);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"params_start\": %zu,\n", summary->params_start);
    fprintf(fp, "  \"params_final\": %zu,\n", summary->params_final);
    fprintf(fp, "  \"tokens\": %llu,\n", (unsigned long long)summary->tokens);
    fprintf(fp, "  \"flops_per_token\": %.6f,\n", summary->flops_per_token);
    fprintf(fp, "  \"flops_total\": %.6f,\n", summary->flops_total);
    fprintf(fp, "  \"peak_rss_bytes\": %zu,\n", summary->peak_rss_bytes);
    fprintf(fp, "  \"max_bn2\": %.6f,\n", summary->max_bn2);
    fprintf(fp, "  \"max_logit_delta\": %.9e,\n", summary->max_logit_delta);
    fprintf(fp, "  \"bpc_start\": %.6f,\n", summary->bpc_start);
    fprintf(fp, "  \"bpc_final\": %.6f,\n", summary->bpc_final);
    fprintf(fp, "  \"grow_events\": %llu,\n", (unsigned long long)summary->grow_events);
    fprintf(fp, "  \"shrink_events\": %llu,\n", (unsigned long long)summary->shrink_events);
    fprintf(fp, "  \"hold_events\": %llu,\n", (unsigned long long)summary->hold_events);
    fprintf(fp, "  \"rollback_events\": %llu,\n", (unsigned long long)summary->rollback_events);
    fprintf(fp, "  \"events\": [");
    for (size_t i = 0; i < n_events; i++) {
        const WuBuScaleEvent *e = &events[i];
        fprintf(fp, "%s\n    {\"step\": %llu, \"kind\": ", (i == 0u) ? "" : ",",
                (unsigned long long)e->step);
        wubu_json_write_quoted(fp, e->kind);
        fprintf(fp, ", \"params_before\": %zu, \"params_after\": %zu, "
                    "\"max_logit_delta\": %.9e, \"bpc_before\": %.6f, "
                    "\"bpc_after\": %.6f, \"max_bn2\": %.6f, "
                    "\"effective_rank_fraction\": %.6f, \"null_space_ratio\": %.6f, "
                    "\"fisher_rao_trace\": %.9e, \"entropy\": %.6f, \"loops\": %u, "
                    "\"reason\": ",
                e->params_before, e->params_after, e->max_logit_delta,
                e->bpc_before, e->bpc_after, e->max_bn2,
                e->effective_rank_fraction, e->null_space_ratio,
                e->fisher_rao_trace, e->entropy, e->loops);
        wubu_json_write_quoted(fp, e->reason);
        fputc('}', fp);
    }
    fprintf(fp, "%s]\n}\n", (n_events > 0u) ? "\n  " : "");
    int rc = fclose(fp);
    return (rc == 0) ? 0 : -3;
}

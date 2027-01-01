/* Double-precision activation path for gradient-free (finite-difference) loss
 * evaluation.  Every hidden activation of the all-on sequential forward is
 * kept in double precision so the finite-difference reference is not limited
 * by f32 activation rounding.  Returns NAN when the model uses a feature
 * combination this path does not cover (caller then falls back to the f32
 * forward). */

static void w64_gemm(size_t M, size_t N, size_t K,
                     const double *A, const double *B, double *C)
{
    for (size_t m = 0; m < M; m++) {
        for (size_t n = 0; n < N; n++) {
            double acc = 0.0;
            const double *arow = A + m * K;
            const double *brow = B + n * K;
            for (size_t k = 0; k < K; k++) acc += arow[k] * brow[k];
            C[m * N + n] = acc;
        }
    }
}

static void w64_rmsnorm_fwd(const double *x, const double *w, double *y,
                            double *rrms_out, size_t T, size_t D)
{
    const double eps = 1e-5;
    for (size_t t = 0; t < T; t++) {
        const double *xt = x + t * D;
        double *yt = y + t * D;
        double ss = 0.0;
        for (size_t j = 0; j < D; j++) ss += xt[j] * xt[j];
        double r = 1.0 / sqrt(ss / (double)D + eps);
        if (rrms_out) rrms_out[t] = r;
        for (size_t j = 0; j < D; j++) yt[j] = xt[j] * r * w[j];
    }
}

static void w64_hyp_rmsnorm_fwd(const double *x, const double *w, double *y,
                                double *rrms_out, size_t T, size_t D,
                                double c, double qmax)
{
    const double eps = 1e-5;
    const double inv_D = 1.0 / (double)D;
    for (size_t t = 0; t < T; t++) {
        const double *xt = x + t * D;
        double *yt = y + t * D;
        double u2 = 0.0;
        for (size_t j = 0; j < D; j++) u2 += xt[j] * xt[j];
        double m2 = u2 * inv_D;
        double g = hyp_norm_conformal(c, qmax, m2, NULL, NULL);
        double inv = 1.0 / sqrt(g * g * m2 + eps);
        for (size_t j = 0; j < D; j++) yt[j] = w[j] * g * xt[j] * inv;
        if (rrms_out) rrms_out[t] = g * inv;
    }
}

static void w64_conv1d_silu_fwd(const double *xn1, const double *conv_w,
                                const double *conv_b, double *cz, double *xc,
                                size_t T, size_t D)
{
    for (size_t t = 0; t < T; t++) {
        const double *xnt = xn1 + t * D;
        double *czt = cz + t * D;
        double *xct = xc + t * D;
        for (size_t j = 0; j < D; j++) {
            const double *wj = conv_w + j * WUBU_MODEL_CONV_K;
            double z = conv_b[j];
            for (size_t k = 0; k < WUBU_MODEL_CONV_K && k <= t; k++)
                z += wj[k] * xn1[(t - k) * D + j];
            czt[j] = z;
            xct[j] = xnt[j] + z * sigmoid_d(z);
        }
    }
}

/* Euclidean-parameter row map (ball projection) on a double vector. */
static void w64_ep_row_fwd(const WuBuConfig *cfg, const double *z, double *p, size_t d)
{
    double rr = (double)cfg->euclidparam_radius;
    if (!(rr > 0.0) || !isfinite(rr)) rr = 1.0;
    double c = 1.0 / (rr * rr);
    double mx = 0.0;
    for (size_t i = 0; i < d; i++) { double a = fabs(z[i]); if (a > mx) mx = a; }
    double r = 0.0;
    if (mx > 0.0 && isfinite(mx)) {
        double ss = 0.0;
        for (size_t i = 0; i < d; i++) { double v = z[i] / mx; ss += v * v; }
        r = mx * sqrt(ss);
    }
    double R = 1.0 / sqrt(c);
    double s;
    if (r < 1e-12) {
        s = 0.5;
    } else {
        double u = 0.5 * sqrt(c) * r;
        double t = tanh(u);
        const double margin = 1e-12;
        double lim = R * (1.0 - margin);
        if (t > 1.0 - margin) t = 1.0 - margin;
        s = (R * t) / r;
        if (s * r > lim) s = lim / r;
    }
    for (size_t i = 0; i < d; i++) p[i] = s * z[i];
}

/* Windowed LoxoRel transport on double activations. */
static int w64_loxo_window_forward(const WuBuLoxoRelCfg *cfg, double beta,
                                   const double *x, size_t T, size_t H, size_t DH,
                                   size_t win, const uint8_t *doc_reset_mask,
                                   double *out)
{
    if (!cfg || !x || !out || win == 0u) return -1;
    const size_t W = (T < win) ? T : win;
    const size_t td = (W ? W : 1u) * DH;
    double *xb = (double *)malloc(td * sizeof(double));
    double *ob = (double *)malloc(td * sizeof(double));
    double *taus = (double *)malloc((W ? W : 1u) * sizeof(double));
    if (!xb || !ob || !taus) { free(xb); free(ob); free(taus); return -1; }
    size_t last_reset = 0u;
    for (size_t t = 0; t < T; t++) {
        if (doc_reset_mask && doc_reset_mask[t]) last_reset = t;
        size_t start = (t + 1u < win) ? 0u : (t + 1u - win);
        if (start < last_reset) start = last_reset;
        const size_t len = t + 1u - start;
        for (size_t i = 0; i < len; i++) taus[i] = (double)i;
        for (size_t h = 0; h < H; h++) {
            for (size_t i = 0; i < len; i++)
                for (size_t j = 0; j < DH; j++)
                    xb[i * DH + j] = x[((start + i) * H + h) * DH + j];
            if (wubu_loxorel_attention_forward(cfg, (uint32_t)h, xb, xb, xb,
                                               taus, len, beta, ob) != 0) {
                free(xb); free(ob); free(taus);
                return -1;
            }
            const double *last = ob + (len - 1u) * DH;
            for (size_t j = 0; j < DH; j++)
                out[(t * H + h) * DH + j] = last[j];
        }
    }
    free(xb); free(ob); free(taus);
    return 0;
}

/* Riemannian / Euclidean RoPE on a double activation slab. */
static void w64_rope_rotate(const WuBuConfig *cfg, double c, double *u,
                            size_t T, size_t H, size_t DH, size_t pos)
{
    const double rope_base = (double)cfg->rope_base;
    if (rope_base <= 0.0 || DH < 2u) return;
    const double ctx_scale = (double)cfg->ctx_scale;
    const double yarn_scale = (double)cfg->rope_yarn_scale;
    const uint32_t yarn_orig_ctx = cfg->rope_yarn_orig_ctx;
    const uint32_t fallback_ctx = cfg->ctx_len;
    const uint32_t max_ctx = cfg->max_ctx;
    const size_t half = DH / 2u;
    const double qmax = wubu_ball_norm_limit(cfg);
    const double q = (qmax > 0.0 && qmax < 1.0) ? qmax : 0.5;
    const double inv_DH = 1.0 / (double)DH;
    const bool hyp = (cfg->hyp_rope != 0u);
    for (size_t t = 0; t < T; t++) {
        const double pos_eff = (double)(pos + t);
        for (size_t h = 0; h < H; h++) {
            double *uh = u + (t * H + h) * DH;
            double g = 1.0;
            if (hyp) {
                double hn2 = 0.0;
                for (size_t j = 0; j < DH; j++) hn2 += uh[j] * uh[j];
                double rq = c * hn2 * inv_DH / q;
                if (rq > 40.0) rq = 40.0;
                if (rq < 0.0) rq = 0.0;
                g = 1.0 / (1.0 - q * tanh(rq));
            }
            for (size_t j = 0; j < half; j++) {
                double amp = 1.0;
                double freq = hyp_rope_eff_freq(NULL, (float)rope_base, (float)ctx_scale,
                                                (float)yarn_scale, yarn_orig_ctx,
                                                fallback_ctx, max_ctx, DH, j, &amp);
                double theta = pos_eff * freq * g;
                double cs = cos(theta) * amp;
                double sn = sin(theta) * amp;
                double x0 = uh[2u * j], x1 = uh[2u * j + 1u];
                uh[2u * j]      = x0 * cs - x1 * sn;
                uh[2u * j + 1u] = x0 * sn + x1 * cs;
            }
        }
    }
}

/* Multi-hop embedding self-attention (double activations). */static int w64_multihop_forward(const WuBuMultihopCfg *cfg,
                                const double *x, size_t T, size_t D,
                                double *out)
{
    if (!cfg || !x || !out || T == 0u || D == 0u) return -1;
    if (cfg->hops == 0u) { memcpy(out, x, T * D * sizeof(double)); return 0; }
    size_t max_nb = (size_t)cfg->hops * (size_t)cfg->edge_window + 1u;
    if (max_nb > T) max_nb = T;
    double *p = (double *)malloc(max_nb * sizeof(double));
    double *score = (double *)malloc(max_nb * sizeof(double));
    double *y = (double *)malloc(D * sizeof(double));
    if (!p || !score || !y) { free(p); free(score); free(y); return -1; }
    for (size_t t = 0; t < T; t++) {
        size_t reach = (size_t)cfg->hops * (size_t)cfg->edge_window;
        size_t j0 = (t > reach) ? (t - reach) : 0u;
        size_t n = t - j0 + 1u;
        double mx = -INFINITY;
        for (size_t k = 0; k < n; k++) {
            size_t j = j0 + k;
            double diff2 = 0.0;
            for (size_t d = 0; d < D; d++) {
                double td = x[t * D + d] - x[j * D + d];
                diff2 += td * td;
            }
            size_t hd = (t > j) ? (t - j) : (j - t);
            double hop = (hd == 0u) ? 0.0
                : (double)((hd + (size_t)cfg->edge_window - 1u) / (size_t)cfg->edge_window);
            score[k] = -hop / cfg->tau - cfg->geo_scale * diff2;
            if (score[k] > mx) mx = score[k];
        }
        double sum = 0.0;
        for (size_t k = 0; k < n; k++) {
            double e = exp(score[k] - mx);
            p[k] = isfinite(e) ? e : 0.0;
            sum += p[k];
        }
        if (!(sum > 0.0) || !isfinite(sum)) {
            for (size_t k = 0; k < n; k++) p[k] = 0.0;
            p[t - j0] = 1.0;
        } else {
            for (size_t k = 0; k < n; k++) p[k] /= sum;
        }
        for (size_t d = 0; d < D; d++) y[d] = 0.0;
        for (size_t k = 0; k < n; k++)
            for (size_t d = 0; d < D; d++) y[d] += p[k] * x[(j0 + k) * D + d];
        if (cfg->ball_limit > 0.0) {
            double r2 = 0.0;
            for (size_t d = 0; d < D; d++) r2 += y[d] * y[d];
            double r = sqrt(r2);
            if (r > cfg->ball_limit) {
                double s = (0.999 * cfg->ball_limit) / r;
                for (size_t d = 0; d < D; d++) y[d] *= s;
            }
        }
        for (size_t d = 0; d < D; d++) out[t * D + d] = y[d];
    }
    free(p); free(score); free(y);
    return 0;
}

/* DeltaNet-2 block forward (double activations). */
static void w64_delta_block_forward(const WuBuModel *m, const double *P,
                                    size_t layer,
                                    const double *xc, size_t T,
                                    const uint8_t *reset_mask,
                                    double *kraw_all, double *qraw_all, double *v_all,
                                    double *alpha_all, double *beta_all,
                                    double *o_concat, double *out_l)
{
    const size_t D  = m->cfg.d_model;
    const size_t H  = m->cfg.n_heads;
    const size_t R  = effective_delta_rank(&m->cfg);
    const size_t DR = H * R;
    const double eps = 1e-6;
    const double state_clip = (double)m->cfg.delta_state_clip;
    const double slow_decay = (double)m->cfg.delta_slow_decay;
    const double slow_mix = (double)m->cfg.delta_slow_mix;
    const double surprise_gain = (double)m->cfg.delta_surprise_gate;
    const double integral_mix = (double)m->cfg.delta_integral_mix;
    const bool use_slow = (slow_mix > 0.0);
    const bool use_surprise = (surprise_gain > 0.0);
    const bool use_integral = (integral_mix > 0.0);
    const bool use_decoupled = (m->cfg.delta_decoupled_gates != 0u && m->lo_delta_be != SIZE_MAX);
    const bool use_dec_scale = (m->cfg.delta_decay_write_scale != 0u);
    const double *lp = P + m->off_layers + layer * m->layer_stride;
    const double *be_bias = use_decoupled ? (lp + m->lo_delta_be) : NULL;
    const double *wk = lp + m->lo_delta_wk;
    const double *wq = lp + m->lo_delta_wq;
    const double *wv = lp + m->lo_delta_wv;
    const double *wa = lp + m->lo_delta_wa;
    const double *ba = lp + m->lo_delta_ba;
    const double *wb = lp + m->lo_delta_wb;
    const double *bb = lp + m->lo_delta_bb;
    const double *wo = lp + m->lo_delta_wo;

    w64_gemm(T, DR, D, xc, wk, kraw_all);
    w64_gemm(T, DR, D, xc, wq, qraw_all);
    w64_gemm(T, DR, D, xc, wv, v_all);
    w64_gemm(T, H,  D, xc, wa, alpha_all);
    w64_gemm(T, H,  D, xc, wb, beta_all);

    for (size_t h = 0; h < H; h++) {
        double S[WUBU_DELTA_MAX_R * WUBU_DELTA_MAX_R];
        double S_slow[WUBU_DELTA_MAX_R * WUBU_DELTA_MAX_R];
        double S_int[WUBU_DELTA_MAX_R * WUBU_DELTA_MAX_R];
        memset(S, 0, sizeof(double) * R * R);
        memset(S_slow, 0, sizeof(double) * R * R);
        memset(S_int, 0, sizeof(double) * R * R);
        double int_steps = 0.0;
        const double erase_scale = use_decoupled ? sigmoid_d(be_bias[h]) : 1.0;
        double gam = slow_decay;
        if (gam < 0.0) gam = 0.0;
        if (gam > 0.9999) gam = 0.9999;
        double mix = slow_mix;
        if (mix > 1.0) mix = 1.0;

        for (size_t t = 0; t < T; t++) {
            if (reset_mask && reset_mask[t]) {
                memset(S, 0, sizeof(double) * R * R);
                if (use_slow) memset(S_slow, 0, sizeof(double) * R * R);
                if (use_integral) { memset(S_int, 0, sizeof(double) * R * R); int_steps = 0.0; }
            }
            const double *kr = kraw_all + t * DR + h * R;
            const double *qr = qraw_all + t * DR + h * R;
            const double *vt = v_all    + t * DR + h * R;
            double k[WUBU_DELTA_MAX_R], q[WUBU_DELTA_MAX_R], e[WUBU_DELTA_MAX_R];
            double nk = eps, nq = eps;
            for (size_t r = 0; r < R; r++) {
                nk += kr[r] * kr[r];
                nq += qr[r] * qr[r];
            }
            double rkn = 1.0 / sqrt(nk), rqn = 1.0 / sqrt(nq);
            for (size_t r = 0; r < R; r++) {
                k[r] = kr[r] * rkn;
                q[r] = qr[r] * rqn;
            }
            double alpha = sigmoid_d(alpha_all[t * H + h] + ba[h]);
            double beta  = sigmoid_d(beta_all[t * H + h]  + bb[h]);
            alpha_all[t * H + h] = alpha;
            beta_all[t * H + h]  = beta;

            double k_n2 = 0.0;
            for (size_t j = 0; j < R; j++) k_n2 += k[j] * k[j];
            for (size_t i = 0; i < R; i++) {
                double pi = 0.0;
                for (size_t j = 0; j < R; j++) pi += S[i * R + j] * k[j];
                e[i] = vt[i] - (alpha * erase_scale) * pi;
            }
            double beta_eff = beta;
            if (use_dec_scale) beta_eff *= (1.0 - alpha);
            if (use_surprise) {
                double ms_e = 0.0;
                for (size_t i = 0; i < R; i++) ms_e += e[i] * e[i];
                ms_e /= (double)R;
                beta_eff *= sigmoid_d(surprise_gain * (ms_e - 1.0));
            }
            double max_be = (k_n2 > 1e-12) ? ((2.0 - 1e-3) / k_n2) : 2.0;
            if (beta_eff > max_be) beta_eff = max_be;
            double sn2 = 0.0;
            for (size_t i = 0; i < R; i++) {
                double be = beta_eff * e[i];
                for (size_t j = 0; j < R; j++) {
                    double vnew = alpha * S[i * R + j] + be * k[j];
                    S[i * R + j] = vnew;
                    sn2 += vnew * vnew;
                }
            }
            if (use_integral) {
                int_steps += 1.0;
                double inv_t = 1.0 / int_steps;
                for (size_t i = 0; i < R; i++)
                    for (size_t j = 0; j < R; j++)
                        S_int[i * R + j] += (vt[i] * k[j] - S_int[i * R + j]) * inv_t;
            }
            if (state_clip > 0.0 && sn2 > state_clip * state_clip) {
                double sc = state_clip / sqrt(sn2);
                for (size_t idx = 0; idx < R * R; idx++) S[idx] *= sc;
            }
            if (use_slow)
                for (size_t idx = 0; idx < R * R; idx++)
                    S_slow[idx] = gam * S_slow[idx] + (1.0 - gam) * S[idx];
            double *oo = o_concat + t * DR + h * R;
            const double imix = use_integral ? integral_mix : 0.0;
            for (size_t i = 0; i < R; i++) {
                double acc = 0.0;
                if (use_slow) {
                    for (size_t j = 0; j < R; j++)
                        acc += ((1.0 - mix) * S[i * R + j] + mix * S_slow[i * R + j]) * q[j];
                } else {
                    for (size_t j = 0; j < R; j++) acc += S[i * R + j] * q[j];
                }
                if (use_integral) {
                    double iacc = 0.0;
                    for (size_t j = 0; j < R; j++) iacc += S_int[i * R + j] * q[j];
                    acc = (1.0 - imix) * acc + imix * iacc;
                }
                oo[i] = acc;
            }
        }
    }
    w64_gemm(T, D, DR, o_concat, wo, out_l);
}

/* SO(d) nest rotation forward on a double vector (same parameterisation as
 * wubu_nest_rot_forward). */
static int w64_nest_rot_forward(int d, const double *raw, const double *x,
                                double *y, int identity)
{
    if (d <= 0 || !x || !y) return -1;
    if (d == 4) {
        if (identity || !raw) {
            for (int i = 0; i < 4; i++) y[i] = x[i];
            return 0;
        }
        double qL[4], qR[4], qRc[4], xv[4], t[4];
        for (int i = 0; i < 4; i++) xv[i] = x[i];
        for (int i = 0; i < 4; i++) { qL[i] = raw[i]; qR[i] = raw[4 + i]; }
        double nL = sqrt(qL[0] * qL[0] + qL[1] * qL[1] + qL[2] * qL[2] + qL[3] * qL[3]);
        double nR = sqrt(qR[0] * qR[0] + qR[1] * qR[1] + qR[2] * qR[2] + qR[3] * qR[3]);
        if (nL < 1e-12) { qL[0] = 1.0; qL[1] = qL[2] = qL[3] = 0.0; } else
            for (int i = 0; i < 4; i++) qL[i] /= nL;
        if (nR < 1e-12) { qR[0] = 1.0; qR[1] = qR[2] = qR[3] = 0.0; } else
            for (int i = 0; i < 4; i++) qR[i] /= nR;
        qRc[0] = qR[0]; qRc[1] = -qR[1]; qRc[2] = -qR[2]; qRc[3] = -qR[3];
        t[0] = qL[0]*xv[0] - qL[1]*xv[1] - qL[2]*xv[2] - qL[3]*xv[3];
        t[1] = qL[0]*xv[1] + qL[1]*xv[0] + qL[2]*xv[3] - qL[3]*xv[2];
        t[2] = qL[0]*xv[2] - qL[1]*xv[3] + qL[2]*xv[0] + qL[3]*xv[1];
        t[3] = qL[0]*xv[3] + qL[1]*xv[2] - qL[2]*xv[1] + qL[3]*xv[0];
        y[0] = t[0]*qRc[0] - t[1]*qRc[1] - t[2]*qRc[2] - t[3]*qRc[3];
        y[1] = t[0]*qRc[1] + t[1]*qRc[0] + t[2]*qRc[3] - t[3]*qRc[2];
        y[2] = t[0]*qRc[2] - t[1]*qRc[3] + t[2]*qRc[0] + t[3]*qRc[1];
        y[3] = t[0]*qRc[3] + t[1]*qRc[2] - t[2]*qRc[1] + t[3]*qRc[0];
        return 0;
    }
    for (int i = 0; i < d; i++) y[i] = x[i];
    if (identity || !raw) return 0;
    const int pairs = d / 2;
    for (int k = 0; k < pairs; k++) {
        const int cc = 2 * k;
        y[cc] = -y[cc];
        const double *rk = raw + (size_t)k * (size_t)d;
        double n2 = 0.0, dot = 0.0;
        for (int i = 0; i < d; i++) { n2 += rk[i] * rk[i]; dot += rk[i] * y[i]; }
        if (n2 < 1e-24) continue;
        const double s = 2.0 * dot / n2;
        for (int i = 0; i < d; i++) y[i] -= s * rk[i];
    }
    return 0;
}

/* Ball attention forward (double activations, hyperbolic). */
static double w64_wba_sigmoid(double x)
{
    if (x >= 0.0) { double e = exp(-x); return 1.0 / (1.0 + e); }
    double e = exp(x);
    return e / (1.0 + e);
}

static void w64_wba_clamp_ball(double c, double *p, size_t d, double bound)
{
    double r2 = 0.0;
    for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
    if (!isfinite(r2)) return;
    double q = c * r2;
    if (q > bound) {
        double s = sqrt(bound / q);
        for (size_t j = 0; j < d; j++) p[j] *= s;
    }
}

static void w64_wba_lift(double c, double tau, const double *u, double *p, size_t d)
{
    double u2 = 0.0;
    for (size_t j = 0; j < d; j++) u2 += u[j] * u[j];
    if (!isfinite(u2)) { for (size_t j = 0; j < d; j++) p[j] = 0.0; return; }
    double denom = 1.0 + tau * u2;
    double inv_s = (denom > 0.0 && isfinite(denom)) ? 1.0 / sqrt(denom) : 0.0;
    double w[512];
    for (size_t j = 0; j < d; j++) w[j] = u[j] * inv_s;
    wubu_exp_map_zero(c, w, p, d);
}

static void w64_wba_midpoint(double c, const double *const *pts, const double *wgt,
                             int n, double *out, size_t d, double meps, double bound)
{
    double mK[512];
    for (size_t j = 0; j < d; j++) mK[j] = 0.0;
    double S = 0.0;
    for (int i = 0; i < n; i++) {
        const double *p = pts[i];
        double r2 = 0.0;
        for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
        double a = 1.0 - c * r2;
        if (a < meps) a = meps;
        double gamma = 2.0 / a - 1.0;
        double wi = wgt ? wgt[i] : 1.0;
        S += wi * gamma;
        double scale = 2.0 * wi / a;
        for (size_t j = 0; j < d; j++) mK[j] += scale * p[j];
    }
    if (fabs(S) < 1e-15) S = 1e-15;
    double invS = 1.0 / S;
    double k2 = 0.0;
    for (size_t j = 0; j < d; j++) { mK[j] *= invS; k2 += mK[j] * mK[j]; }
    double inside = 1.0 - c * k2;
    if (inside < 1e-15) inside = 1e-15;
    double denom = 1.0 + sqrt(inside);
    for (size_t j = 0; j < d; j++) out[j] = mK[j] / denom;
    w64_wba_clamp_ball(c, out, d, bound);
}

static double w64_wba_geo_score(double c, double beta, const double *q,
                                const double *k, size_t d, double deps)
{
    double diff2 = 0.0, q2 = 0.0, k2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dq = q[j] - k[j];
        diff2 += dq * dq;
        q2 += q[j] * q[j];
        k2 += k[j] * k[j];
    }
    if (!isfinite(diff2) || !isfinite(q2) || !isfinite(k2) || !(c > 0.0)) return 0.0;
    double d1 = 1.0 - c * q2;
    if (d1 < deps) d1 = deps;
    double d2 = 1.0 - c * k2;
    if (d2 < deps) d2 = deps;
    double delta = 2.0 * c * diff2 / (d1 * d2);
    if (!isfinite(delta)) delta = 1e300;
    double f;
    if (delta < 1e-6) {
        f = 2.0 * delta * (1.0 - delta / 6.0);
    } else {
        double a = acosh(1.0 + delta);
        f = a * a;
    }
    double D2 = f / c;
    double s = -0.5 * beta * D2 / sqrt((double)d);
    return isfinite(s) ? s : 0.0;
}

static int w64_ball_attn_forward(const WuBuBallAttnCfg *cfg,
                                 const double *x, const double *ln_w,
                                 const double *w_q, const double *w_k,
                                 const double *w_v, const double *w_o,
                                 const double *alpha_c_val, const double *log_beta,
                                 size_t T, double *out)
{
    double tun_ball_q = 0.998, tun_lb_lim = 20.0, tun_geo_eps = 1e-9;
    double tun_mid_eps = 1e-12, tun_rms_eps = 1e-5, tun_qk_eps = 1e-5;
    double tun_diff_lam = -1.4;
    wubu_ball_attn_tunables_get_scalars(&tun_ball_q, &tun_lb_lim, &tun_geo_eps,
                                        &tun_mid_eps, &tun_rms_eps, &tun_qk_eps,
                                        &tun_diff_lam);
    if (!cfg || !x || !out || T == 0u || cfg->attn_window == 0u) return -1;
    const size_t D  = (size_t)cfg->d_model;
    const size_t H  = (size_t)cfg->n_heads;
    const size_t DH = (size_t)cfg->d_head;
    const size_t W  = (size_t)cfg->attn_window;
    if (D == 0u || H == 0u || DH == 0u || DH > 512u || H > WUBU_BALL_ATTN_MAX_HEADS) return -1;
    const bool euc = (cfg->euclidean_mode != 0);
    const double tau = cfg->tangent_beta;
    const double rho = cfg->nest_decay;
    const bool use_nest = (!euc && rho > 0.0 && T > W);
    const size_t win_eff = (T < W) ? T : W;
    const size_t max_slots = win_eff + (use_nest ? 1u : 0u);
    if (max_slots == 0u || max_slots > 8192u) return -1;

    double cmin = cfg->c_min, cmax = cfg->c_max;
    if (!isfinite(cmin) || !isfinite(cmax) || cmax <= 0.0) return -1;
    if (cmin < 0.0) cmin = 0.0;
    if (cmin > cmax) { double sw = cmin; cmin = cmax; cmax = sw; }
    double floor_c = cmax * 1e-6;
    if (floor_c < 1e-12) floor_c = 1e-12;
    if (cmin < floor_c) cmin = floor_c;

    double c_head[WUBU_BALL_ATTN_MAX_HEADS];
    double c_scalar = 0.0;
    if (alpha_c_val) {
        c_scalar = wubu_ball_attn_curvature(cfg->c_min, cfg->c_max, *alpha_c_val);
    }
    if (c_scalar < floor_c) c_scalar = floor_c;
    if (c_scalar > cmax) c_scalar = cmax;
    for (size_t h = 0; h < H; h++) c_head[h] = c_scalar;

    double *beta_h = (double *)malloc(H * sizeof(double));
    double *xn = (double *)malloc(T * D * sizeof(double));
    double *rrms = (double *)malloc(T * sizeof(double));
    double *Uq = (double *)malloc(T * D * sizeof(double));
    double *Uk = (double *)malloc(T * D * sizeof(double));
    double *Uv = (double *)malloc(T * D * sizeof(double));
    double *q = (double *)malloc(T * D * sizeof(double));
    double *k = (double *)malloc(T * D * sizeof(double));
    double *v = (double *)malloc(T * D * sizeof(double));
    double *y = (double *)calloc(T * D, sizeof(double));
    double *knest = use_nest ? (double *)calloc((T - W) * D, sizeof(double)) : NULL;
    double *vnest = use_nest ? (double *)calloc((T - W) * D, sizeof(double)) : NULL;
    if (!beta_h || !xn || !rrms || !Uq || !Uk || !Uv || !q || !k || !v || !y ||
        (use_nest && (!knest || !vnest))) {
        free(beta_h); free(xn); free(rrms); free(Uq); free(Uk); free(Uv);
        free(q); free(k); free(v); free(y); free(knest); free(vnest);
        return -1;
    }
    for (size_t h = 0; h < H; h++) {
        double lb = log_beta[h];
        double lblim = tun_lb_lim;
        if (lb > lblim) lb = lblim;
        if (lb < -lblim) lb = -lblim;
        beta_h[h] = exp(lb);
    }
    w64_rmsnorm_fwd(x, ln_w, xn, rrms, T, D);
    w64_gemm(T, D, D, xn, w_q, Uq);
    w64_gemm(T, D, D, xn, w_k, Uk);
    w64_gemm(T, D, D, xn, w_v, Uv);

    for (size_t h = 0; h < H; h++) {
        const double c_h = c_head[h];
        for (size_t t = 0; t < T; t++) {
            size_t base = t * D + h * DH;
            double uq[512], uk[512], uv[512];
            for (size_t j = 0; j < DH; j++) { uq[j] = Uq[base + j]; uk[j] = Uk[base + j]; uv[j] = Uv[base + j]; }
            if (euc) {
                for (size_t j = 0; j < DH; j++) { q[base + j] = uq[j]; k[base + j] = uk[j]; v[base + j] = uv[j]; }
            } else {
                w64_wba_lift(c_h, tau, uq, q + base, DH);
                w64_wba_lift(c_h, tau, uk, k + base, DH);
                w64_wba_lift(c_h, tau, uv, v + base, DH);
            }
        }
    }

    if (use_nest) {
        for (size_t e = 0; e < T - W; e++) {
            for (size_t h = 0; h < H; h++) {
                const double c_h = c_head[h];
                size_t ebase = e * D + h * DH;
                if (e == 0u) {
                    memcpy(knest + ebase, k + ebase, DH * sizeof(double));
                    memcpy(vnest + ebase, v + ebase, DH * sizeof(double));
                } else {
                    const double *kpts[2] = { knest + (e - 1u) * D + h * DH, k + ebase };
                    const double *vpts[2] = { vnest + (e - 1u) * D + h * DH, v + ebase };
                    double w2[2] = { rho, 1.0 };
                    if (cfg->hyp_evict) {
                        const double *a = kpts[0], *b = kpts[1];
                        double diff2 = 0.0, na2 = 0.0, nb2 = 0.0;
                        for (size_t j = 0; j < DH; j++) {
                            double dj = a[j] - b[j];
                            diff2 += dj * dj; na2 += a[j] * a[j]; nb2 += b[j] * b[j];
                        }
                        double da = 1.0 - c_h * na2; if (da < 1e-7) da = 1e-7;
                        double db = 1.0 - c_h * nb2; if (db < 1e-7) db = 1e-7;
                        double z = (2.0 * c_h * diff2) / (da * db);
                        w2[1] = 0.5 + z / (1.0 + z);
                    }
                    w64_wba_midpoint(c_h, kpts, w2, 2, knest + ebase, DH,
                                     tun_mid_eps, tun_ball_q);
                    w64_wba_midpoint(c_h, vpts, w2, 2, vnest + ebase, DH,
                                     tun_mid_eps, tun_ball_q);
                }
            }
        }
    }

    const double inv_sqD = 1.0 / sqrt((double)DH);
    double *scores = (double *)malloc(max_slots * sizeof(double));
    double *pw = (double *)malloc(max_slots * sizeof(double));
    const double **kp = (const double **)malloc(max_slots * sizeof(*kp));
    const double **vp = (const double **)malloc(max_slots * sizeof(*vp));
    if (!scores || !pw || !kp || !vp) {
        free(scores); free(pw); free(kp); free(vp);
        free(beta_h); free(xn); free(rrms); free(Uq); free(Uk); free(Uv);
        free(q); free(k); free(v); free(y); free(knest); free(vnest);
        return -1;
    }
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            const double c_h = c_head[h];
            int nslots;
            size_t kh = h;
            if (cfg->kv_groups > 0u && cfg->kv_groups < cfg->n_heads &&
                (cfg->n_heads % cfg->kv_groups) == 0u) {
                size_t gsz = (size_t)(cfg->n_heads / cfg->kv_groups);
                kh = h / gsz;
            }
            if (!use_nest) {
                if (t < W) {
                    for (size_t i = 0; i <= t; i++) {
                        kp[i] = k + i * D + kh * DH;
                        vp[i] = v + i * D + kh * DH;
                    }
                    nslots = (int)(t + 1u);
                } else {
                    for (size_t i = 0; i < W; i++) {
                        size_t s = t - W + 1u + i;
                        kp[i] = k + s * D + kh * DH;
                        vp[i] = v + s * D + kh * DH;
                    }
                    nslots = (int)W;
                }
            } else {
                if (t < W) {
                    for (size_t i = 0; i <= t; i++) {
                        kp[i] = k + i * D + kh * DH;
                        vp[i] = v + i * D + kh * DH;
                    }
                    nslots = (int)(t + 1u);
                } else {
                    kp[0] = knest + (t - W) * D + kh * DH;
                    vp[0] = vnest + (t - W) * D + kh * DH;
                    for (size_t i = 1; i <= W; i++) {
                        size_t s = t - W + i;
                        kp[i] = k + s * D + kh * DH;
                        vp[i] = v + s * D + kh * DH;
                    }
                    nslots = (int)(W + 1u);
                }
            }
            const double *qt = q + t * D + h * DH;
            for (int i = 0; i < nslots; i++) {
                double sc;
                if (euc) {
                    double dot = 0.0;
                    for (size_t j = 0; j < DH; j++) dot += qt[j] * kp[i][j];
                    sc = beta_h[h] * dot * inv_sqD;
                } else {
                    sc = w64_wba_geo_score(c_h, beta_h[h], qt, kp[i], DH, tun_geo_eps);
                }
                if (cfg->score_softcap > 0.0)
                    sc = cfg->score_softcap * tanh(sc / cfg->score_softcap);
                scores[i] = sc;
            }
            double mx = -1e30;
            for (int i = 0; i < nslots; i++) if (scores[i] > mx) mx = scores[i];
            double sum = 0.0;
            for (int i = 0; i < nslots; i++) { pw[i] = exp(scores[i] - mx); sum += pw[i]; }
            if (!(sum > 0.0) || !isfinite(sum)) {
                double uni = 1.0 / (double)nslots;
                for (int i = 0; i < nslots; i++) pw[i] = uni;
            } else {
                for (int i = 0; i < nslots; i++) pw[i] /= sum;
            }
            if (euc) {
                double *yt = y + t * D + h * DH;
                for (size_t j = 0; j < DH; j++) yt[j] = 0.0;
                for (int i = 0; i < nslots; i++)
                    for (size_t j = 0; j < DH; j++) yt[j] += pw[i] * vp[i][j];
            } else {
                double mP[512], yh[512];
                w64_wba_midpoint(c_h, vp, pw, nslots, mP, DH,
                                 tun_mid_eps, tun_ball_q);
                wubu_log_map_zero(c_h, mP, yh, DH);
                for (size_t j = 0; j < DH; j++) y[t * D + h * DH + j] = yh[j];
            }
        }
    }
    free(scores); free(pw); free(kp); free(vp);

    if (cfg->attn_diff && (H % 2u) == 0u) {
        double *y_raw = (double *)malloc(T * D * sizeof(double));
        if (!y_raw) {
            free(beta_h); free(xn); free(rrms); free(Uq); free(Uk); free(Uv);
            free(q); free(k); free(v); free(y); free(knest); free(vnest);
            return -1;
        }
        memcpy(y_raw, y, T * D * sizeof(double));
        for (size_t g = 0; g < H / 2u; g++) {
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g]
                                          : tun_diff_lam;
            double lam = 1.0 / (1.0 + exp(-raw));
            for (size_t t = 0; t < T; t++) {
                size_t b1 = t * D + (2u * g) * DH;
                size_t b2 = t * D + (2u * g + 1u) * DH;
                for (size_t j = 0; j < DH; j++) {
                    double y1 = y_raw[b1 + j], y2 = y_raw[b2 + j];
                    y[b1 + j] = y1 - lam * y2;
                    y[b2 + j] = y2 - lam * y1;
                }
            }
        }
        free(y_raw);
    }
    w64_gemm(T, D, D, y, w_o, out);
    if (cfg->mix_scale > 0.0) {
        double ms = cfg->mix_scale;
        for (size_t i = 0; i < T * D; i++) out[i] *= ms;
    }
    free(beta_h); free(xn); free(rrms); free(Uq); free(Uk); free(Uv);
    free(q); free(k); free(v); free(y); free(knest); free(vnest);
    return 0;
}

/* ---- Curvature router (double activations) ---- */
typedef struct { double g, jm, dg_raw, bn2; int clamped; } W64CurvBranch;

static void w64_curv_branch_eval(uint32_t k, double raw, double curv_max, double curv_lo,
                                 double r2, W64CurvBranch *out)
{
    const double cmax = (curv_max > 0.0) ? curv_max : 1.0;
    double clo = curv_lo;
    if (!(clo > 0.0) || clo >= cmax) clo = 1e-3 * cmax;
    memset(out, 0, sizeof(*out));
    if (k == 0u) {  /* hyperbolic */
        double s = w64_wba_sigmoid(raw);
        double kappa = clo + (cmax - clo) * s;
        double dkappa = (cmax - clo) * s * (1.0 - s);
        double a = sqrt(kappa) * sqrt(r2);
        double g, q;
        if (a < 1e-6) { g = 1.0 - a * a / 3.0; q = -2.0 / 3.0; }
        else { double t = tanh(a); g = t / a; q = (a * (1.0 - t * t) - t) / (a * a * a); }
        out->g = g; out->jm = q * kappa;
        out->dg_raw = 0.5 * q * r2 * dkappa;
        out->bn2 = g * g * kappa * r2;
        out->clamped = 0;
    } else if (k == 1u) {  /* euclidean */
        double th = tanh(raw);
        out->g = 1.0 + cmax * th;
        out->jm = 0.0;
        out->dg_raw = cmax * (1.0 - th * th);
        out->bn2 = 0.0;
        out->clamped = 0;
    } else {  /* spherical */
        double s = w64_wba_sigmoid(raw);
        double kappa = clo + (cmax - clo) * s;
        double dkappa = (cmax - clo) * s * (1.0 - s);
        double a = sqrt(kappa) * sqrt(r2);
        int clamped = 0;
        if (a > 1.5) { a = 1.5; clamped = 1; }
        double g, q;
        if (a < 1e-6) { g = 1.0 - a * a / 6.0; q = -1.0 / 3.0; }
        else { double sn = sin(a), co = cos(a); g = sn / a; q = (a * co - sn) / (a * a * a); }
        out->g = g;
        out->jm = clamped ? 0.0 : (q * kappa);
        out->dg_raw = clamped ? 0.0 : (0.5 * q * r2 * dkappa);
        out->bn2 = clamped ? (kappa * g * g * r2) : (g * g * kappa * r2);
        out->clamped = clamped;
    }
}

static void w64_curv_softmax3(const double z[3], double p[3])
{
    double mx = z[0];
    if (z[1] > mx) mx = z[1];
    if (z[2] > mx) mx = z[2];
    double sum = 0.0;
    for (int k = 0; k < 3; k++) { p[k] = exp(z[k] - mx); sum += p[k]; }
    if (!(sum > 0.0) || !isfinite(sum)) { p[0] = p[1] = p[2] = 1.0 / 3.0; return; }
    for (int k = 0; k < 3; k++) p[k] /= sum;
}

static void w64_curv_topk(const double z[3], uint32_t topk, uint32_t sel[2], double w[3])
{
    if (topk < 1u) topk = 1u;
    if (topk > 2u) topk = 2u;
    uint32_t order[3] = {0u, 1u, 2u};
    for (uint32_t i = 0; i < 3u; i++)
        for (uint32_t j = i + 1u; j < 3u; j++)
            if (z[order[j]] > z[order[i]] ||
                (z[order[j]] == z[order[i]] && order[j] < order[i])) {
                uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
    for (uint32_t k = 0; k < 3u; k++) w[k] = 0.0;
    double sum = 0.0;
    for (uint32_t i = 0; i < topk; i++) sum += exp(z[order[i]]);
    if (!(sum > 0.0) || !isfinite(sum)) {
        for (uint32_t i = 0; i < topk; i++) {
            sel[i < 2u ? i : 1u] = order[i];
            w[order[i]] = 1.0 / (double)topk;
        }
        return;
    }
    for (uint32_t i = 0; i < topk; i++) {
        sel[i < 2u ? i : 1u] = order[i];
        w[order[i]] = exp(z[order[i]]) / sum;
    }
}

static double w64_curv_router_forward(const WuBuModel *m, const double *P,
                                      const double *x, const double *r,
                                      size_t T, size_t D, size_t H,
                                      double *out)
{
    const size_t off = wubu_curv_router_layer_offset(m);
    if (off == SIZE_MAX) return 0.0;
    const double *params = P + off;
    const uint32_t topk_cfg = m->cfg.curv_router;
    const uint32_t topk = (topk_cfg >= 2u) ? 2u : 1u;
    const size_t DH = D / H;
    const double eps = 1e-12;
    const double *rw = params;
    const double *rb = params + 3u * D;
    const double *raw = params + 3u * D + 3u;
    const double alpha = 1.0 + tanh(params[3u * D + 6u]);
    const double gain = tanh(params[3u * D + 7u]);
    const double cmax = (double)m->cfg.curv_router_curv_max;
    const double clo = (double)m->cfg.curv_router_curv_lo;
    double load[3] = {0.0, 0.0, 0.0};
    double mean_prob[3] = {0.0, 0.0, 0.0};
    for (size_t t = 0; t < T; t++) {
        const double *rt = r + t * D;
        double z[3];
        for (int k = 0; k < 3; k++) {
            double acc = rb[k];
            const double *row = rw + (size_t)k * D;
            for (size_t j = 0; j < D; j++) acc += row[j] * rt[j];
            z[k] = acc;
        }
        double p[3];
        w64_curv_softmax3(z, p);
        uint32_t ssel[2] = {0u, 0u};
        double w[3];
        w64_curv_topk(z, topk, ssel, w);
        load[ssel[0]] += 1.0;
        for (int k = 0; k < 3; k++) mean_prob[k] += p[k];
        const double *xt = x + t * D;
        double *ot = out + t * D;
        for (size_t h = 0; h < H; h++) {
            const size_t base = h * DH;
            double r2 = 0.0;
            for (size_t j = 0; j < DH; j++) r2 += xt[base + j] * xt[base + j];
            if (r2 < eps) r2 = eps;
            W64CurvBranch bl[3];
            double wdelta = 0.0;
            for (uint32_t i = 0; i < topk; i++) {
                uint32_t k = ssel[i];
                w64_curv_branch_eval(k, raw[k], cmax, clo, r2, &bl[k]);
                wdelta += w[k] * (bl[k].g - 1.0);
            }
            const double A = alpha + gain * wdelta;
            for (size_t j = 0; j < DH; j++) ot[base + j] = A * xt[base + j];
        }
    }
    if (T > 0u) {
        for (int k = 0; k < 3; k++) { load[k] /= (double)T; mean_prob[k] /= (double)T; }
    }
    double bal = 0.0;
    for (int k = 0; k < 3; k++) bal += mean_prob[k] * mean_prob[k];
    return (double)m->cfg.curv_router_bal * (3.0 * bal);
}

/* ---- Curvature Mixture-of-Experts (double activations) ---- */
static double w64_cm_softplus(double x)
{
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

static double w64_cm_silu(double x) { return x * sigmoid_d(x); }

static void w64_cm_rmsnorm(const double *u, double *y, size_t d, double eps)
{
    double ss = 0.0;
    for (size_t i = 0; i < d; i++) ss += u[i] * u[i];
    double inv = 1.0 / sqrt(ss / (double)d + eps);
    for (size_t i = 0; i < d; i++) y[i] = u[i] * inv;
}

static double w64_moe_expert_curvature(double curv_raw, double curv_floor)
{
    double c = w64_cm_softplus(curv_raw) + curv_floor;
    double lo = (curv_floor > 1e-12) ? (curv_floor * 1e-3) : 1e-8;
    if (!isfinite(c) || c < lo) c = lo;
    if (c > 1.0 - 1e-6) c = 1.0 - 1e-6;
    return c;
}

static int w64_curv_moe_forward(const WuBuCurvMoECfg *cfg,
                                const double *w_gate_all, const double *w_up_all,
                                const double *w_down_all, const double *proto_all,
                                const double *curv_raw_all,
                                const double *h, const double *x_mlp, size_t T,
                                double *out, double *out_aux)
{
    const uint32_t E = cfg->n_experts, k = cfg->top_k, D = cfg->dim, Fe = cfg->hidden;
    if (E == 0u || D == 0u || Fe == 0u || k == 0u || k > E || k > 64u) return -1;
    const double c_l = cfg->layer_curv;
    const double temp = cfg->temperature;
    const double eps = (cfg->eps > 0.0) ? cfg->eps : 1e-6;
    const double blim = (cfg->ball_limit > 0.0) ? cfg->ball_limit : 0.999;
    double *hbuf = (double *)malloc((size_t)D * sizeof(double));
    double *hp   = (double *)malloc((size_t)D * sizeof(double));
    double *yp   = (double *)malloc((size_t)D * sizeof(double));
    double *pe   = (double *)malloc((size_t)D * sizeof(double));
    double *u    = (double *)malloc((size_t)D * sizeof(double));
    double *un   = (double *)malloc((size_t)D * sizeof(double));
    double *tang = (double *)malloc((size_t)D * sizeof(double));
    double *zpre = (double *)malloc((size_t)D * sizeof(double));
    double *logits = (double *)malloc((size_t)E * sizeof(double));
    double *pall = (double *)calloc((size_t)T * (size_t)E, sizeof(double));
    double *wg = (double *)calloc((size_t)T * (size_t)k, sizeof(double));
    double *loads = (double *)calloc((size_t)E, sizeof(double));
    double *hh = (double *)malloc((size_t)Fe * sizeof(double));
    if (!hbuf || !hp || !yp || !pe || !u || !un || !tang || !zpre || !logits ||
        !pall || !wg || !loads || !hh) {
        free(hbuf); free(hp); free(yp); free(pe); free(u); free(un); free(tang);
        free(zpre); free(logits); free(pall); free(wg); free(loads); free(hh);
        return -1;
    }
    for (size_t t = 0; t < T; t++) {
        const double *hf = h + t * (size_t)D;
        for (uint32_t i = 0; i < D; i++) hbuf[i] = hf[i];
        double n2 = 0.0;
        for (uint32_t i = 0; i < D; i++) n2 += hbuf[i] * hbuf[i];
        double scale = 1.0;
        if (n2 > 0.0 && c_l * n2 > blim) scale = sqrt(blim / (c_l * n2));
        for (uint32_t i = 0; i < D; i++) hp[i] = hbuf[i] * scale;

        double row_max = -1e30;
        for (uint32_t e = 0; e < E; e++) {
            const double *pef = proto_all + (size_t)e * D;
            for (uint32_t i = 0; i < D; i++) pe[i] = pef[i];
            double logit;
            if (cfg->euclid) {
                const double *xf = x_mlp + t * (size_t)D;
                double s = 0.0;
                for (uint32_t i = 0; i < D; i++) s += xf[i] * pe[i];
                logit = s / (sqrt((double)D) * temp);
            } else {
                double ce = w64_moe_expert_curvature(curv_raw_all[e], cfg->curv_floor);
                double ys = sqrt(c_l / ce);
                for (uint32_t i = 0; i < D; i++) yp[i] = hp[i] * ys;
                double dist = wubu_ball_moe_dist(ce, yp, pe, D);
                if (!isfinite(dist)) dist = 0.0;
                logit = -(dist * dist) / temp;
            }
            if (!isfinite(logit)) logit = -1e30;
            logits[e] = logit;
            if (logit > row_max) row_max = logit;
        }
        double zsum = 0.0;
        for (uint32_t e = 0; e < E; e++) {
            double v = exp(logits[e] - row_max);
            pall[t * (size_t)E + e] = v;
            zsum += v;
        }
        if (zsum > 0.0)
            for (uint32_t e = 0; e < E; e++) pall[t * (size_t)E + e] /= zsum;

        uint32_t chosen[64];
        uint8_t used[256];
        if (E > 256u) { free(hbuf); free(hp); free(yp); free(pe); free(u); free(un);
                        free(tang); free(zpre); free(logits); free(pall); free(wg);
                        free(loads); free(hh); return -1; }
        memset(used, 0, E);
        for (uint32_t j = 0; j < k; j++) {
            uint32_t best = 0u;
            double bestv = -1e300;
            for (uint32_t e = 0; e < E; e++) {
                if (used[e]) continue;
                double v = logits[e] + (cfg->bias ? (double)cfg->bias[e] : 0.0);
                if (v > bestv) { bestv = v; best = e; }
            }
            used[best] = 1u;
            chosen[j] = best;
            loads[best] += 1.0;
        }
        double smax = -1e300;
        for (uint32_t j = 0; j < k; j++) {
            double v = logits[chosen[j]];
            if (v > smax) smax = v;
        }
        double wsum = 0.0;
        for (uint32_t j = 0; j < k; j++) {
            double w = exp(logits[chosen[j]] - smax);
            wg[t * (size_t)k + j] = w;
            wsum += w;
        }
        if (wsum > 0.0)
            for (uint32_t j = 0; j < k; j++) wg[t * (size_t)k + j] /= wsum;

        double *of = out + t * (size_t)D;
        for (uint32_t i = 0; i < D; i++) of[i] = 0.0;
        for (uint32_t j = 0; j < k; j++) {
            const uint32_t e = chosen[j];
            const double ce = w64_moe_expert_curvature(curv_raw_all[e], cfg->curv_floor);
            if (cfg->euclid) {
                const double *xf = x_mlp + t * (size_t)D;
                for (uint32_t i = 0; i < D; i++) u[i] = xf[i];
                w64_cm_rmsnorm(u, un, D, eps);
            } else {
                double ys = sqrt(c_l / ce);
                for (uint32_t i = 0; i < D; i++) yp[i] = hp[i] * ys;
                if (wubu_ball_moe_log_zero(ce, yp, u, D) != 0) {
                    free(hbuf); free(hp); free(yp); free(pe); free(u); free(un);
                    free(tang); free(zpre); free(logits); free(pall); free(wg);
                    free(loads); free(hh); return -1;
                }
                w64_cm_rmsnorm(u, un, D, eps);
            }
            const double *wg_e = w_gate_all + (size_t)e * Fe * D;
            const double *wu_e = w_up_all   + (size_t)e * Fe * D;
            const double *wd_e = w_down_all + (size_t)e * D * Fe;
            double *a = tang + (size_t)D;  /* reuse buffers not needed */
            (void)a;
            for (uint32_t i = 0; i < Fe; i++) {
                double sa = 0.0, sb = 0.0;
                const double *row_g = wg_e + (size_t)i * D;
                const double *row_u = wu_e + (size_t)i * D;
                for (uint32_t p = 0; p < D; p++) {
                    sa += row_g[p] * un[p];
                    sb += row_u[p] * un[p];
                }
                hh[i] = w64_cm_silu(sa) * sb;
            }
            for (uint32_t i = 0; i < D; i++) {
                double s = 0.0;
                const double *row_d = wd_e + (size_t)i * Fe;
                for (uint32_t p = 0; p < Fe; p++) s += row_d[p] * hh[p];
                tang[i] = s;
            }
            double zval[64];
            double *zbuf = zval;
            double *zdyn = NULL;
            if (D > 64u) { zdyn = (double *)malloc((size_t)D * sizeof(double)); zbuf = zdyn; }
            if (!zbuf) {
                free(hbuf); free(hp); free(yp); free(pe); free(u); free(un);
                free(tang); free(zpre); free(logits); free(pall); free(wg);
                free(loads); free(hh); return -1;
            }
            if (cfg->euclid) {
                for (uint32_t i = 0; i < D; i++) { zpre[i] = tang[i]; zbuf[i] = tang[i]; }
            } else {
                if (wubu_ball_moe_exp_zero(ce, tang, zpre, D) != 0) {
                    free(zdyn);
                    free(hbuf); free(hp); free(yp); free(pe); free(u); free(un);
                    free(tang); free(zpre); free(logits); free(pall); free(wg);
                    free(loads); free(hh); return -1;
                }
                double sc = sqrt(ce / c_l);
                for (uint32_t i = 0; i < D; i++) zbuf[i] = zpre[i] * sc;
            }
            double g = wg[t * (size_t)k + j];
            for (uint32_t i = 0; i < D; i++) of[i] += g * zbuf[i];
            free(zdyn);
        }
    }
    double aux = 0.0;
    if (cfg->balance > 0.0 && T > 0u) {
        const double denom = (double)T * (double)k;
        double sum = 0.0;
        for (uint32_t e = 0; e < E; e++) {
            double pe_bar = 0.0;
            for (size_t t = 0; t < T; t++) pe_bar += pall[t * (size_t)E + e];
            pe_bar /= (double)T;
            double f = loads[e] / denom;
            sum += f * pe_bar;
        }
        aux = cfg->balance * (double)E * sum;
    }
    if (out_aux) *out_aux = aux;
    free(hbuf); free(hp); free(yp); free(pe); free(u); free(un); free(tang);
    free(zpre); free(logits); free(pall); free(wg); free(loads); free(hh);
    return 0;
}

/* ---- Tail loss (logits + Lorentz mix + CE/Z) on double activations ---- */
static double w64_tail_loss(const WuBuModel *m, const double *P, const double *xf,
                            size_t T, const uint8_t *tokens, double softcap, double zl)
{
    const size_t D = (size_t)m->cfg.d_model;
    const size_t V = (size_t)m->cfg.vocab_size;
    const bool lm_factor = (m->cfg.tie_embeddings == 0u && m->cfg.lm_rank > 0u &&
                            m->off_lm_up != SIZE_MAX);
    const double *lm_w = (m->off_lm_w == SIZE_MAX) ? NULL : (P + m->off_lm_w);
    const double *lm_up = lm_factor ? (P + m->off_lm_up) : NULL;
    const double *lm_dn = lm_factor ? (P + m->off_lm_dn) : NULL;
    const double *lm_b = P + m->off_lm_b;
    double *lg = (double *)malloc(T * V * sizeof(double));
    if (!lg) return 0.0;
    const bool geo_on = (m->cfg.geodesic_decode != 0u && m->off_geo_tau != SIZE_MAX);
    if (geo_on) {
        const double g_tau = wubu_geo_tau_from_raw(&m->cfg, P[m->off_geo_tau]);
        const double g_curv = wubu_geo_curvature(m);
        const double max_d2 = wubu_geo_max_sqdist(&m->cfg);
        const double sqrtc = sqrt(g_curv), inv_sqrtc = 1.0 / sqrtc;
        const double inv_sqrtd = 1.0 / sqrt((double)D);
        double *xt = (double *)malloc(T * D * sizeof(double));
        double *et = (double *)malloc(V * D * sizeof(double));
        double *pp = (double *)malloc(T * D * sizeof(double));
        double *ee = (double *)malloc(V * D * sizeof(double));
        double *np = (double *)malloc(T * sizeof(double));
        double *ne = (double *)malloc(V * sizeof(double));
        double *emb = (double *)malloc(V * D * sizeof(double));
        bool gok = xt && et && pp && ee && np && ne && emb;
        if (gok) {
            if (wubu_ep_embed_on(&m->cfg)) {
                for (size_t v = 0; v < V; v++)
                    w64_ep_row_fwd(&m->cfg, P + m->off_emb + v * D, emb + v * D, D);
            } else {
                for (size_t i = 0; i < V * D; i++) emb[i] = P[m->off_emb + i];
            }
            for (size_t i = 0; i < T; i++) {
                double *ti = xt + i * D;
                for (size_t j = 0; j < D; j++) ti[j] = inv_sqrtd * xf[i * D + j];
                double *pi = pp + i * D;
                double q = 0.0;
                wubu_exp_map_zero(g_curv, ti, pi, D);
                for (size_t j = 0; j < D; j++) q += pi[j] * pi[j];
                np[i] = q;
            }
            for (size_t i = 0; i < V; i++) {
                double *ti = et + i * D;
                for (size_t j = 0; j < D; j++) ti[j] = emb[i * D + j];
                double *pi = ee + i * D;
                double q = 0.0;
                wubu_exp_map_zero(g_curv, ti, pi, D);
                for (size_t j = 0; j < D; j++) q += pi[j] * pi[j];
                ne[i] = q;
            }
        }
        (void)sqrtc;
        if (gok) {
            for (size_t t = 0; t < T; t++) {
                const double *pt = pp + t * D;
                double A = 1.0 - g_curv * np[t];
                if (A < 1e-12) A = 1e-12;
                for (size_t v = 0; v < V; v++) {
                    const double *ev = ee + v * D;
                    double diff2 = 0.0;
                    for (size_t j = 0; j < D; j++) {
                        double dj = pt[j] - ev[j];
                        diff2 += dj * dj;
                    }
                    double B = 1.0 - g_curv * ne[v];
                    if (B < 1e-12) B = 1e-12;
                    double delta = 2.0 * g_curv * diff2 / (A * B);
                    if (!(delta > 0.0) || !isfinite(delta)) delta = 0.0;
                    double dist = wubu_geo_acosh1p(delta) * inv_sqrtc;
                    double d2 = dist * dist;
                    if (!isfinite(d2) || d2 > max_d2) d2 = max_d2;
                    lg[t * V + v] = -d2 / g_tau;
                }
            }
        } else {
            for (size_t i = 0; i < T * V; i++) lg[i] = 0.0;
        }
        free(xt); free(et); free(pp); free(ee); free(np); free(ne); free(emb);
    } else if (lm_factor) {
        const size_t R = (size_t)m->cfg.lm_rank;
        double *hr = (double *)malloc(T * R * sizeof(double));
        if (!hr) { free(lg); return 0.0; }
        for (size_t t = 0; t < T; t++)
            for (size_t r = 0; r < R; r++) {
                double acc = 0.0;
                for (size_t j = 0; j < D; j++) acc += xf[t * D + j] * lm_up[r * D + j];
                hr[t * R + r] = acc;
            }
        for (size_t t = 0; t < T; t++)
            for (size_t v = 0; v < V; v++) {
                double acc = 0.0;
                for (size_t r = 0; r < R; r++) acc += hr[t * R + r] * lm_dn[v * R + r];
                lg[t * V + v] = acc;
            }
        free(hr);
    } else if (m->cfg.euclidparam_readout != 0u) {
        double *row = (double *)malloc(D * sizeof(double));
        if (!row) { free(lg); return 0.0; }
        for (size_t v = 0; v < V; v++) {
            w64_ep_row_fwd(&m->cfg, P + m->off_lm_w + v * D, row, D);
            for (size_t t = 0; t < T; t++) {
                double acc = 0.0;
                for (size_t j = 0; j < D; j++) acc += xf[t * D + j] * row[j];
                lg[t * V + v] = acc;
            }
        }
        free(row);
    } else {
        for (size_t t = 0; t < T; t++)
            for (size_t v = 0; v < V; v++) {
                double acc = 0.0;
                for (size_t j = 0; j < D; j++) acc += xf[t * D + j] * lm_w[v * D + j];
                lg[t * V + v] = acc;
            }
    }
    const bool lorentz_on = (m->cfg.lorentz_readout != 0u) && !lm_factor &&
                            (m->off_lm_w != SIZE_MAX || m->off_emb != SIZE_MAX);
    if (lorentz_on) {
        const bool emb_rows = (m->off_lm_w == SIZE_MAX && m->off_emb != SIZE_MAX);
        const double *rows = P + (emb_rows ? m->off_emb : m->off_lm_w);
        const bool ep_rows = emb_rows
            ? (m->cfg.euclidparam_embed != 0u && m->cfg.emb_unit_norm == 0u)
            : (m->cfg.euclidparam_readout != 0u);
        const double c = wubu_lorentz_cfg_curv(&m->cfg);
        const double g = sigmoid_d(P[m->off_lorentz_mix]);
        const double sc = P[m->off_lorentz_scale];
        double *hp = (double *)malloc(V * D * sizeof(double));
        if (hp) {
            double *pd = (double *)malloc(D * sizeof(double));
            double *rowe = (double *)malloc(D * sizeof(double));
            if (pd && rowe) {
                for (size_t v = 0; v < V; v++) {
                    const double *row = rows + v * D;
                    if (ep_rows) {
                        w64_ep_row_fwd(&m->cfg, row, rowe, D);
                        row = rowe;
                    }
                    for (size_t j = 0; j < D; j++) pd[j] = row[j];
                    wubu_lorentz_project_to_ball(c, pd, hp + v * D, D);
                }
                double *hd = (double *)malloc(D * sizeof(double));
                double *u = (double *)malloc(D * sizeof(double));
                if (hd && u) {
                    for (size_t t = 0; t < T; t++) {
                        for (size_t j = 0; j < D; j++) hd[j] = xf[t * D + j];
                        wubu_lorentz_project_to_ball(c, hd, u, D);
                        for (size_t v = 0; v < V; v++) {
                            double base = lg[t * V + v];
                            double lor = wubu_lorentz_score(c, u, hp + v * D, D);
                            lg[t * V + v] = (1.0 - g) * base + g * sc * lor;
                        }
                    }
                }
                free(hd); free(u);
            }
            free(pd); free(rowe);
            free(hp);
        }
    }
    double total = 0.0;
    for (size_t t = 0; t < T; t++) {
        const double *row = lg + t * V;
        double mx = -1e300;
        for (size_t v = 0; v < V; v++) {
            double z = row[v] + lm_b[v];
            if (softcap > 0.0) z = softcap * tanh(z / softcap);
            if (z > mx) mx = z;
        }
        double sum = 0.0;
        for (size_t v = 0; v < V; v++) {
            double z = row[v] + lm_b[v];
            if (softcap > 0.0) z = softcap * tanh(z / softcap);
            sum += exp(z - mx);
        }
        double lse = mx + log(sum > 1e-300 ? sum : 1e-300);
        double zt = row[tokens[t + 1u]] + lm_b[tokens[t + 1u]];
        if (softcap > 0.0) zt = softcap * tanh(zt / softcap);
        if (zl > 0.0) total += zl * lse * lse;
        total += lse - zt;
    }
    free(lg);
    return total;
}

/* ---- Ball flow-matching auxiliary loss (double activations, no grad) ---- */
static uint64_t w64_flow_mix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double w64_flow_uniform(uint64_t seed, uint64_t idx)
{
    uint64_t h = w64_flow_mix64(seed ^ (idx * 0xD1B54A32D192ED03ULL));
    return (double)(h >> 11) * (1.0 / 9007199254740992.0);
}

static double w64_flow_normal(uint64_t seed, uint64_t idx)
{
    uint64_t s = seed ^ (idx * 0x9E3779B97F4A7C15ULL);
    uint64_t a = w64_flow_mix64(s);
    uint64_t b = w64_flow_mix64(s ^ 0xA5A5A5A5A5A5A5A5ULL);
    double u1 = ((double)(a >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = (double)(b >> 11) * (1.0 / 9007199254740992.0);
    double r = sqrt(-2.0 * log(u1));
    return r * cos(6.28318530717958647692 * u2);
}

typedef struct { double c; const double *w, *b, *wt; size_t d; } W64FlowCtx;

static void w64_flow_linear_field(const double *x, double t, double *v, void *ctx)
{
    const W64FlowCtx *lc = (const W64FlowCtx *)ctx;
    for (size_t j = 0; j < lc->d; j++) {
        double acc = lc->b[j] + lc->wt[j] * t;
        const double *row = lc->w + j * lc->d;
        for (size_t k = 0; k < lc->d; k++) acc += row[k] * x[k];
        v[j] = acc;
    }
}

static double w64_ball_flow_loss(const double *w, const double *b, const double *wt,
                                 const double *h, size_t T, size_t D, double c,
                                 double noise, uint64_t seed, int steps,
                                 double *out_off)
{
    if (!w || !b || !wt || !h || T == 0u || D == 0u) return 0.0;
    if (steps < 1) steps = 1;
    if (steps > 32) steps = 32;
    const double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
    const double inv_n = 1.0 / ((double)T * (double)D);
    const double scale = 1.0 / sqrt((double)D);
    double loss = 0.0, max_off = 0.0;
    double *xr = (double *)malloc(D * sizeof(double));
    double *x1 = (double *)malloc(D * sizeof(double));
    double *x0 = (double *)malloc(D * sizeof(double));
    double *mu = (double *)malloc(D * sizeof(double));
    double *vt = (double *)malloc(D * sizeof(double));
    double *vp = (double *)malloc(D * sizeof(double));
    double *vnoise = (double *)malloc(D * sizeof(double));
    double *gvec = (double *)malloc(D * sizeof(double));
    double *vec = (double *)malloc(D * sizeof(double));
    double *ymu = (double *)malloc(D * sizeof(double));
    double *y0 = (double *)malloc(D * sizeof(double));
    double *path = (double *)malloc((size_t)(steps + 1) * D * sizeof(double));
    if (!xr || !x1 || !x0 || !mu || !vt || !vp || !vnoise || !gvec || !vec ||
        !ymu || !y0 || !path) {
        free(xr); free(x1); free(x0); free(mu); free(vt); free(vp);
        free(vnoise); free(gvec); free(vec); free(ymu); free(y0); free(path);
        return 0.0;
    }
    W64FlowCtx lc = { cc, w, b, wt, D };
    for (size_t i = 0; i < T; i++) {
        const double *hi = h + i * D;
        for (size_t j = 0; j < D; j++) xr[j] = hi[j] * scale;
        wubu_lorentz_project_to_ball(cc, xr, x1, D);
        uint64_t tok_seed = seed ^ (uint64_t)i * 0x9E3779B97F4A7C15ULL;
        for (size_t j = 0; j < D; j++) vnoise[j] = noise * w64_flow_normal(tok_seed, j);
        wubu_exp_map_x(cc, x1, vnoise, y0, D);
        wubu_ball_barrier(cc, WUBU_BALL_EPS, y0, x0, D);
        double t = 0.1 + 0.8 * w64_flow_uniform(seed, i + 1u);
        wubu_log_map_x(cc, x0, x1, gvec, D);
        for (size_t j = 0; j < D; j++) vec[j] = t * gvec[j];
        wubu_exp_map_x(cc, x0, vec, ymu, D);
        wubu_ball_barrier(cc, WUBU_BALL_EPS, ymu, mu, D);
        wubu_log_map_x(cc, mu, x1, vt, D);
        double inv_one_minus_t = 1.0 / (1.0 - t);
        for (size_t j = 0; j < D; j++) vt[j] *= inv_one_minus_t;
        for (size_t j = 0; j < D; j++) {
            double acc = b[j] + wt[j] * t;
            const double *row = w + j * D;
            for (size_t k = 0; k < D; k++) acc += row[k] * mu[k];
            vp[j] = acc;
        }
        double off = cc * wubu_vec_norm_sq(mu, D) - (1.0 - WUBU_BALL_EPS);
        if (off > max_off) max_off = off;
        double tok_loss = 0.0;
        for (size_t j = 0; j < D; j++) {
            double diff = vp[j] - vt[j];
            tok_loss += 0.5 * diff * diff * inv_n;
        }
        double dt = (1.0 - t) / (double)steps;
        memcpy(path, mu, D * sizeof(double));
        for (int s = 0; s < steps; s++) {
            double tau = t + (double)s * dt;
            wubu_ball_flow_heun_step(cc, path + (size_t)s * D,
                                     path + (size_t)(s + 1) * D,
                                     tau, dt, w64_flow_linear_field, &lc, D);
            off = cc * wubu_vec_norm_sq(path + (size_t)(s + 1) * D, D)
                  - (1.0 - WUBU_BALL_EPS);
            if (off > max_off) max_off = off;
        }
        const double *x_end = path + (size_t)steps * D;
        for (size_t j = 0; j < D; j++) {
            double diff = x_end[j] - x1[j];
            tok_loss += 0.5 * diff * diff * inv_n;
        }
        loss += tok_loss;
    }
    free(xr); free(x1); free(x0); free(mu); free(vt); free(vp);
    free(vnoise); free(gvec); free(vec); free(ymu); free(y0); free(path);
    if (out_off) *out_off = max_off;
    return loss;
}

/* ---- Entailment-cone auxiliary loss (double activations) ---- */
static double w64_entail_cone_loss(const WuBuModel *m, const uint8_t *tokens,
                                   size_t T, const double *xf, double curvature)
{
    const WuBuConfig *cfg = &m->cfg;
    const size_t D = (size_t)cfg->d_model;
    if (!tokens || !xf || T < 2u || D == 0u) return 0.0;
    double weight = (double)cfg->entail_cone_weight;
    if (!(weight > 0.0) || !(curvature > 0.0)) return 0.0;
    double aperture = (double)cfg->entail_cone_aperture;
    if (!(aperture > 0.0) || aperture > 1.57079632679489661923) aperture = 0.0;
    uint32_t ps[WUBU_ENTAIL_MAX_PAIRS], pe[WUBU_ENTAIL_MAX_PAIRS];
    uint32_t cs[WUBU_ENTAIL_MAX_PAIRS], ce[WUBU_ENTAIL_MAX_PAIRS];
    size_t np = wubu_hierarchy_span_pairs(tokens, T, ps, pe, cs, ce,
                                          WUBU_ENTAIL_MAX_PAIRS);
    if (np == 0u) return 0.0;
    double limit = wubu_ball_norm_limit(cfg);
    double rmax = 0.9 * sqrt(limit / curvature);
    if (!(rmax > 1e-6)) return 0.0;
    double *work = (double *)malloc(6u * D * sizeof(double));
    if (!work) return 0.0;
    double *hm_p = work, *hm_q = work + D, *pb = work + 2u * D, *qb = work + 3u * D;
    double *gp = work + 4u * D, *gq = work + 5u * D;
    double total = 0.0;
    for (size_t pi = 0u; pi < np; pi++) {
        size_t p_len = (size_t)(pe[pi] - ps[pi]);
        size_t c_len = (size_t)(ce[pi] - cs[pi]);
        if (p_len == 0u || c_len == 0u) continue;
        for (size_t j = 0u; j < D; j++) {
            double sp = 0.0, sq = 0.0;
            for (uint32_t t = ps[pi]; t < pe[pi]; t++) sp += xf[(size_t)t * D + j];
            for (uint32_t t = cs[pi]; t < ce[pi]; t++) sq += xf[(size_t)t * D + j];
            hm_p[j] = sp / (double)p_len;
            hm_q[j] = sq / (double)c_len;
        }
        double hn_p = 0.0, s_p = 0.0, hn_q = 0.0, s_q = 0.0;
        wubu_ec_project_hidden_d(hm_p, D, rmax, pb, &hn_p, &s_p);
        wubu_ec_project_hidden_d(hm_q, D, rmax, qb, &hn_q, &s_q);
        double pair_loss = wubu_ec_pair_loss_grad_d(curvature, aperture, D,
                                                    pb, qb, gp, gq);
        total += pair_loss;
    }
    free(work);
    return weight * total / (double)np;
}

static void w64_shell_topk_weights(const double *logits, size_t H, size_t K, double *out_w)
{
    uint8_t active[512];
    if (H > 512u) { for (size_t i = 0; i < H; i++) out_w[i] = 1.0; return; }
    memset(active, 0, H);
    if (K == 0u || K >= H) { for (size_t h = 0; h < H; h++) out_w[h] = 1.0; return; }
    for (size_t k = 0; k < K; k++) {
        size_t best = 0u;
        double best_v = -1e30;
        for (size_t h = 0; h < H; h++)
            if (!active[h] && logits[h] > best_v) { best_v = logits[h]; best = h; }
        active[best] = 1u;
    }
    double mx = -1e30;
    for (size_t h = 0; h < H; h++) if (active[h] && logits[h] > mx) mx = logits[h];
    double sum = 0.0;
    for (size_t h = 0; h < H; h++) {
        if (active[h]) { out_w[h] = exp(logits[h] - mx); sum += out_w[h]; }
        else out_w[h] = 0.0;
    }
    double scale = (double)H / (sum > 1e-12 ? sum : 1.0);
    for (size_t h = 0; h < H; h++) out_w[h] *= scale;
}

/* ---- All-on sequential forward in double precision (K = 1) ---- */
static double w64_seq_loss(const WuBuModel *m, const uint8_t *tokens, size_t T)
{
    const WuBuConfig *cfg = &m->cfg;
    if (0) return NAN;
    if (cfg->huginn != 0u) return NAN;
    if (cfg->euclidean_mode != 0u) return NAN;
    if (cfg->patch_size > 1u || cfg->patch_mode != 0u) return NAN;
    if (cfg->ngram_buckets == 0u && 0) return NAN;
    if (cfg->bigram_emb != 0u) return NAN;
    if (cfg->lm_rank != 0u || cfg->tie_embeddings != 0u) return NAN;
    if (cfg->mla_rank != 0u) return NAN;
    if (cfg->ternary_proj != 0u) return NAN;
    if (cfg->ffn_topk != 0u || cfg->ffn_act != 0u) return NAN;
    if (cfg->head_gate != 0u || cfg->value_res != 0u || cfg->res_scale != 0u) return NAN;
    if (cfg->orth_inject != 0u) return NAN;
    if (cfg->attn_qk_norm != 0u || cfg->attn_diff != 0u) return NAN;
    if (m->lo_diff_lambda_attn != SIZE_MAX) return NAN;
    if (m->logit_bias_fn != NULL) return NAN;
    if (m->off_flow_w != SIZE_MAX && cfg->ball_flow_weight > 0.0f) { /* supported */ }
    else if (cfg->ball_flow_weight > 0.0f) return NAN;

    const size_t D = (size_t)cfg->d_model, H = (size_t)cfg->n_heads, DH = D / H;
    const size_t F = (size_t)cfg->d_ff;
    const size_t L = (size_t)cfg->n_layers;
    if (D == 0u || H == 0u || L == 0u) return NAN;

    double *P = (double *)malloc((m->n_params ? m->n_params : 1u) * sizeof(double));
    if (!P) return NAN;
    for (size_t i = 0; i < m->n_params; i++) P[i] = (double)m->params[i];

    const bool attn_on = (cfg->attn_window > 0u);
    const bool ssm_on = (cfg->ssm_mask != 0u && m->lo_ssm_contraction_w != SIZE_MAX);
    const bool delta_on = (cfg->delta_mem != 0u);
    const size_t R = delta_on ? effective_delta_rank(cfg) : 0u;
    const size_t DR = H * R;
    const bool transport_on = (cfg->layer_transport != 0u);
    const bool nest_on = (cfg->nest_transition != 0u && m->lo_nest_rot != SIZE_MAX);
    const bool ngram_on = (cfg->ngram_buckets > 0u && m->off_ngram_emb != SIZE_MAX);
    const bool hyp_norm = (cfg->hyp_rmsnorm != 0u);
    const bool einstein_on = (cfg->einstein_readout != 0u);

    uint8_t doc_reset_stack[2048];
    uint8_t *doc_reset_mask = NULL;
    if (cfg->doc_reset_byte > 0u && T > 0u) {
        doc_reset_mask = (T <= 2048u) ? doc_reset_stack : (uint8_t *)malloc(T);
        if (doc_reset_mask) {
            uint8_t rb = (uint8_t)cfg->doc_reset_byte;
            for (size_t t = 0; t < T; t++)
                doc_reset_mask[t] = (t > 0u && tokens[t] == rb) ? 1u : 0u;
        }
    }

    double *x = (double *)calloc(T * D, sizeof(double));
    double *xn1 = (double *)malloc(T * D * sizeof(double));
    double *rr1 = (double *)malloc(T * sizeof(double));
    double *cz = (double *)malloc(T * D * sizeof(double));
    double *xc = (double *)malloc(T * D * sizeof(double));
    double *u = (double *)malloc(T * D * sizeof(double));
    double *a = (double *)malloc(T * D * sizeof(double));
    double *h = (double *)malloc(T * D * sizeof(double));
    double *y = (double *)malloc(T * D * sizeof(double));
    double *x1 = (double *)malloc(T * D * sizeof(double));
    double *xn2 = (double *)malloc(T * D * sizeof(double));
    double *rr2 = (double *)malloc(T * sizeof(double));
    double *gate = (double *)malloc(T * F * sizeof(double));
    double *up = (double *)malloc(T * F * sizeof(double));
    double *mid = (double *)malloc(T * F * sizeof(double));
    double *xnext = (double *)malloc(T * D * sizeof(double));
    double *dtmp_out = NULL;
    if (delta_on) {
        dtmp_out = (double *)malloc(T * D * sizeof(double));
    }
    double *d_kraw = NULL, *d_qraw = NULL, *d_v = NULL, *d_alpha = NULL, *d_beta = NULL;
    double *d_tmp_o = NULL, *d_o = NULL;
    if (delta_on) {
        d_kraw = (double *)malloc(T * DR * sizeof(double));
        d_qraw = (double *)malloc(T * DR * sizeof(double));
        d_v    = (double *)malloc(T * DR * sizeof(double));
        d_alpha = (double *)malloc(T * H * sizeof(double));
        d_beta  = (double *)malloc(T * H * sizeof(double));
        d_tmp_o = (double *)malloc(T * DR * sizeof(double));
        d_o     = (double *)malloc(T * DR * sizeof(double));
    }
    double *attn_out = attn_on ? (double *)malloc(T * D * sizeof(double)) : NULL;
    double *ssm_out = ssm_on ? (double *)malloc(T * D * sizeof(double)) : NULL;
    bool ok = x && xn1 && rr1 && cz && xc && u && a && h && y && x1 && xn2 && rr2 &&
              gate && up && mid && xnext && (!delta_on ||
              (dtmp_out && d_kraw && d_qraw && d_v && d_alpha && d_beta &&
               d_tmp_o && d_o)) && (!attn_on || attn_out) && (!ssm_on || ssm_out);
    if (!ok) {
        free(P); free(x); free(xn1); free(rr1); free(cz); free(xc); free(u); free(a);
        free(h); free(y); free(x1); free(xn2); free(rr2); free(gate); free(up);
        free(mid); free(xnext); free(dtmp_out); free(d_kraw); free(d_qraw);
        free(d_v); free(d_alpha); free(d_beta); free(d_tmp_o); free(d_o);
        free(attn_out); free(ssm_out);
        if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
        return NAN;
    }

    /* --- embeddings --- */
    for (size_t t = 0; t < T; t++) {
        double *dst = x + t * D;
        if (wubu_ep_embed_on(cfg)) {
            double *zrow = (double *)malloc(D * sizeof(double));
            if (!zrow) { ok = false; break; }
            for (size_t j = 0; j < D; j++)
                zrow[j] = P[m->off_emb + (size_t)tokens[t] * D + j];
            w64_ep_row_fwd(cfg, zrow, dst, D);
            free(zrow);
        } else {
            for (size_t j = 0; j < D; j++)
                dst[j] = P[m->off_emb + (size_t)tokens[t] * D + j];
        }
        if (ngram_on) {
            const size_t wstart = (t >= 3u) ? (t - 3u) : 0u;
            size_t wlen = t + 1u - wstart;
            if (wlen > 4u) wlen = 4u;
            for (uint32_t order = 2u; order <= 4u; order++) {
                if (wlen < (size_t)order) continue;
                uint32_t bkt = ngram_hash_tail(tokens + wstart, wlen, order,
                                               cfg->ngram_buckets);
                const double *row = P + m->off_ngram_emb +
                    (((size_t)(order - 2u) * (size_t)cfg->ngram_buckets) + (size_t)bkt) * D;
                for (size_t j = 0; j < D; j++) dst[j] += row[j];
            }
        }
    }
    if (ok && cfg->ball_hops > 0u && T > 1u) {
        WuBuMultihopCfg hc;
        memset(&hc, 0, sizeof(hc));
        hc.hops = cfg->ball_hops;
        hc.edge_window = (cfg->ball_hop_window > 0u) ? cfg->ball_hop_window : 1u;
        hc.tau = (cfg->ball_hop_tau > 0.0f) ? (double)cfg->ball_hop_tau : 1.0;
        hc.geo_scale = (cfg->ball_hop_geo >= 0.0f) ? (double)cfg->ball_hop_geo : 0.0;
        hc.ball_limit = wubu_ball_norm_limit(cfg);
        double *hop_out = (double *)malloc(T * D * sizeof(double));
        if (hop_out && w64_multihop_forward(&hc, x, T, D, hop_out) == 0) {
            memcpy(x, hop_out, T * D * sizeof(double));
        } else {
            ok = false;
        }
        free(hop_out);
    }

    double max_bn2 = 0.0, conf_reg_loss = 0.0, curv_bal_loss = 0.0, moe_aux_loss = 0.0;
    const double lambda_conf = (double)cfg->lambda_conf;
    const double w_conf = (lambda_conf > 0.0) ? (lambda_conf / (double)(L * T * H)) : 0.0;
    const double ball_limit = wubu_ball_norm_limit(cfg);
    const double inv_dh = 1.0 / (double)DH;
    const bool gyro_clip_on = (cfg->gyro_norm_clip > 0.0f && cfg->gyro_norm_clip < 0.999f);
    const bool readout_exp_on = (cfg->conf_readout_exp != 0.0f);
    const bool per_head_curv = (cfg->per_head_curv != 0u);
    const bool adaptive_beta = (cfg->adaptive_tangent_beta != 0u);
    const double tangent_beta_cfg = (double)cfg->tangent_beta;

    for (size_t s = 0; s < L && ok; s++) {
        const size_t l = s;
        const size_t p = wubu_phys_layer(cfg, l);
        const double *lp = P + m->off_layers + p * m->layer_stride;
        const double c = wubu_bounded_curvature(cfg,
            curvature_from_alpha_layer(cfg, wubu_alpha_eff_layer(m, p), (uint32_t)l),
            (uint32_t)l);
        const double *ln1 = lp + m->lo_ln1;
        const double *conv_w = lp + m->lo_conv_w;
        const double *conv_b = lp + m->lo_conv_b;
        const double *w_in = lp + m->lo_w_in;
        const double *w_decay = lp + m->lo_w_decay;
        const double *b_decay = lp + m->lo_b_decay;
        const double *w_out = lp + m->lo_w_out;
        const bool layer_ssm = (cfg->ssm_mask != 0u && l < (size_t)cfg->n_layers &&
                               ((cfg->ssm_mask >> l) & 1u) != 0u);

        if (hyp_norm)
            w64_hyp_rmsnorm_fwd(x, ln1, xn1, rr1, T, D, c, ball_limit);
        else
            w64_rmsnorm_fwd(x, ln1, xn1, rr1, T, D);
        w64_conv1d_silu_fwd(xn1, conv_w, conv_b, cz, xc, T, D);

        if (delta_on) {
            memset(dtmp_out, 0, T * D * sizeof(double));
            w64_delta_block_forward(m, P, p, xc, T, doc_reset_mask,
                                    d_kraw, d_qraw, d_v, d_alpha, d_beta,
                                    d_o, dtmp_out);
        }
        w64_gemm(T, D, D, xc, w_in, u);

        /* RoPE / LoxoRel */
        if (cfg->loxorel != 0u && m->loxo_gamma) {
            WuBuLoxoRelCfg lcfg;
            lcfg.n_heads = (uint32_t)H;
            lcfg.d_head  = (uint32_t)DH;
            lcfg.eps_rel = (double)cfg->loxorel_eps;
            lcfg.gamma   = m->loxo_gamma;
            lcfg.eta     = m->loxo_eta;
            lcfg.omega   = m->loxo_omega;
            const double lbeta = (double)cfg->loxorel_beta / sqrt((double)DH);
            size_t lwin = wubu_effective_byte_window(cfg);
            if (lwin == 0u) lwin = 1u;
            if (lwin > 4096u) lwin = 4096u;
            double *u_out = (double *)malloc(T * D * sizeof(double));
            if (!u_out || w64_loxo_window_forward(&lcfg, lbeta, u, T, H, DH, lwin,
                                                  doc_reset_mask, u_out) != 0) {
                ok = false;
            } else {
                memcpy(u, u_out, T * D * sizeof(double));
            }
            free(u_out);
        } else {
            w64_rope_rotate(cfg, c, u, T, H, DH, 0u);
        }
        if (!ok) break;

        w64_gemm(T, D, D, xc, w_decay, a);
        for (size_t i = 0; i < T * D; i++) a[i] = sigmoid_d(a[i] + b_decay[i % D]);

        /* hyperbolic recurrence */
        for (size_t t = 0; t < T; t++) {
            const double *prev_t = (t > 0 && !(doc_reset_mask && doc_reset_mask[t]))
                ? (h + (t - 1) * D) : NULL;
            const double *ut = u + t * D;
            const double *at = a + t * D;
            double *ht = h + t * D;
            double *yt = y + t * D;
            const double tb = adaptive_beta
                ? (0.05 + 1.95 * sigmoid_d(lp[m->lo_tangent_beta_raw]))
                : tangent_beta_cfg;
            for (size_t hh = 0; hh < H; hh++) {
                const bool euc_head = (cfg->product_head_split > 0u &&
                                       hh < (size_t)cfg->product_head_split);
                const double c_h = euc_head ? (double)cfg->product_euc_curv : (per_head_curv
                    ? wubu_bounded_curvature(cfg,
                          curvature_from_alpha_layer(cfg,
                              wubu_alpha_eff_head(m, p, hh), (uint32_t)l),
                          (uint32_t)l)
                    : c);
                const double sqrt_c_h = sqrt(c_h);
                const size_t base = hh * DH;
                double pvec[512], qvec[512];
                double r_sum = 0.0, pn2 = 0.0, u_n2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    r_sum += at[base + j];
                    double uj = ut[base + j];
                    u_n2 += uj * uj;
                    if (prev_t) pn2 += prev_t[base + j] * prev_t[base + j];
                }
                const double r = r_sum * inv_dh;
                int done_llb = 0;
                if (cfg->llb != 0u && !euc_head) {
                    double x0_llb[512], x1_llb[512], f_llb[512];
                    double x2_llb[512], read_llb[512];
                    WuBuLlbParams lp_llb;
                    wubu_llb_params_from_cfg(cfg, c_h, &lp_llb);
                    if (wubu_llb_anchor_stem(c_h, (double)cfg->llb_stem_r0,
                                             (double)cfg->llb_q_max, x0_llb, DH) == 0) {
                        double u_n2_llb = 0.0;
                        for (size_t j = 0; j < DH; j++) u_n2_llb += ut[base + j] * ut[base + j];
                        const double inv_us_llb = 1.0 / sqrt(1.0 + c_h * tb * u_n2_llb);
                        for (size_t j = 0; j < DH; j++) {
                            x1_llb[j] = prev_t ? prev_t[base + j] : 0.0;
                            f_llb[j] = (1.0 - r) * ut[base + j] * inv_us_llb;
                        }
                        if (wubu_llb_step_forward(&lp_llb, x0_llb, x1_llb, f_llb,
                                                  x2_llb, read_llb, DH) == 0) {
                            double hn2_llb = 0.0;
                            for (size_t j = 0; j < DH; j++) {
                                ht[base + j] = x2_llb[j];
                                yt[base + j] = read_llb[j];
                                hn2_llb += x2_llb[j] * x2_llb[j];
                            }
                            double bn2_llb = c_h * hn2_llb;
                            if (bn2_llb > max_bn2) max_bn2 = bn2_llb;
                            if (w_conf > 0.0) {
                                double denom = 1.0 - bn2_llb;
                                if (denom < 1e-6) denom = 1e-6;
                                conf_reg_loss -= w_conf * log(denom);
                            }
                            done_llb = 1;
                        }
                    }
                }
                if (done_llb) continue;
                const bool uses_prev = (prev_t != NULL && pn2 > 0.0);
                double lam = 0.0;
                if (uses_prev) {
                    double s = sqrt_c_h * sqrt(pn2);
                    if (s > 1.0 - 1e-7) s = 1.0 - 1e-7;
                    lam = (s >= 1e-6) ? (tanh(r * atanh(s)) / s)
                                      : (r + (r * (1.0 - r * r) / 3.0) * (s * s));
                }
                double inv_us = 1.0 / sqrt(1.0 + c_h * tb * u_n2);
                double one_m_r = 1.0 - r;
                double w_n2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    pvec[j] = uses_prev ? (lam * prev_t[base + j]) : 0.0;
                    double wj = one_m_r * (ut[base + j] * inv_us);
                    qvec[j] = wj;
                    w_n2 += wj * wj;
                }
                if (w_n2 >= 1e-24) {
                    double sn = sqrt_c_h * sqrt(w_n2);
                    double factor = tanh(sn) / sn;
                    for (size_t j = 0; j < DH; j++) qvec[j] *= factor;
                }
                if (gyro_clip_on) {
                    double u_clip[512], h_vec[512];
                    wubu_gyro_norm_clip(c_h, (double)cfg->gyro_norm_clip, qvec, u_clip, DH);
                    wubu_mobius_add_norm2(c_h, pvec, u_clip, h_vec, DH);
                    for (size_t j = 0; j < DH; j++) ht[base + j] = h_vec[j];
                } else {
                    double uu = 0.0, vv = 0.0, uv = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double pj = pvec[j], qj = qvec[j];
                        uu += pj * pj; vv += qj * qj; uv += pj * qj;
                    }
                    double A  = 1.0 + 2.0 * c_h * uv + c_h * vv;
                    double B  = 1.0 - c_h * uu;
                    double Dm = 1.0 + 2.0 * c_h * uv + c_h * c_h * uu * vv;
                    if (fabs(Dm) < 1e-15) Dm = 1e-15;
                    double invD = 1.0 / Dm;
                    double Ad = A * invD, Bd = B * invD;
                    for (size_t j = 0; j < DH; j++)
                        ht[base + j] = Ad * pvec[j] + Bd * qvec[j];
                }
                double hn2_r = 0.0;
                for (size_t j = 0; j < DH; j++) hn2_r += ht[base + j] * ht[base + j];
                if (c_h > 0.0 && c_h * hn2_r > ball_limit) {
                    double scale = sqrt(ball_limit / (c_h * hn2_r));
                    for (size_t j = 0; j < DH; j++) ht[base + j] *= scale;
                    hn2_r *= scale * scale;
                }
                double bn2 = c_h * hn2_r;
                if (bn2 > max_bn2) max_bn2 = bn2;
                if (w_conf > 0.0) {
                    double denom = (1.0 - bn2 > 1e-6) ? (1.0 - bn2) : 1e-6;
                    conf_reg_loss -= w_conf * log(denom);
                }
                double f = 1.0 + c_h * hn2_r;
                if (readout_exp_on) {
                    double uu = 1.0 - c_h * hn2_r;
                    if (uu < 1e-6) uu = 1e-6;
                    f *= pow(1.0 / uu, (double)cfg->conf_readout_exp);
                }
                for (size_t j = 0; j < DH; j++) yt[base + j] = f * ht[base + j];
            }
        }
        if (m->lo_shell_gate_w != SIZE_MAX) {
            double sw[512];
            w64_shell_topk_weights(lp + m->lo_shell_gate_w, H, (size_t)cfg->shell_topk, sw);
            for (size_t t = 0; t < T; t++) {
                double *yt = y + t * D;
                for (size_t hh = 0; hh < H; hh++)
                    for (size_t j = 0; j < DH; j++) yt[hh * DH + j] *= sw[hh];
            }
        }
        if (einstein_on) {
            double hbuf[512], emid[512];
            for (size_t t = 0; t < T; t++) {
                const double *ht = h + t * D;
                double *yt = y + t * D;
                for (size_t hh = 0; hh < H; hh++) {
                    double hn2 = 0.0;
                    for (size_t j = 0; j < DH; j++) hn2 += ht[hh * DH + j] * ht[hh * DH + j];
                    double sc = 1.0;
                    if (c * hn2 > ball_limit) sc = sqrt(ball_limit / (c * hn2));
                    for (size_t j = 0; j < DH; j++) hbuf[hh * DH + j] = sc * ht[hh * DH + j];
                }
                wubu_einstein_midpoint_heads(c, hbuf, NULL, H, DH, emid);
                for (size_t hh = 0; hh < H; hh++)
                    for (size_t j = 0; j < DH; j++) yt[hh * DH + j] += 0.25 * emid[j];
            }
        }
        w64_gemm(T, D, D, y, w_out, x1);
        for (size_t i = 0; i < T * D; i++) x1[i] = x[i] + x1[i];
        if (delta_on) {
            for (size_t i = 0; i < T * D; i++) x1[i] += dtmp_out[i];
        }
        if (attn_on) {
            WuBuBallAttnCfg acfg;
            fill_attn_cfg(&acfg, cfg);
            if (m->lo_attn_mix_logit != SIZE_MAX)
                acfg.mix_scale = sigmoid_d(lp[m->lo_attn_mix_logit]);
            int rc = w64_ball_attn_forward(&acfg, x1, lp + m->lo_ln_attn,
                                           lp + m->lo_w_q, lp + m->lo_w_k,
                                           lp + m->lo_w_v, lp + m->lo_w_o,
                                           lp + m->lo_alpha_c_attn,
                                           lp + m->lo_log_beta_attn,
                                           T, attn_out);
            if (rc != 0) { ok = false; break; }
            for (size_t i = 0; i < T * D; i++) x1[i] += attn_out[i];
        }
        if (layer_ssm && ssm_on) {
            WuBuBallSsmCfg scfg;
            wubu_ssm_layer_cfg(cfg, c, &scfg);
            double *spb = (double *)malloc(8u * D * sizeof(double));
            double *sxd = (double *)malloc(T * D * sizeof(double));
            double *syd = (double *)malloc(T * D * sizeof(double));
            WuBuBallSsmState sst;
            bool ssm_ok = (spb && sxd && syd);
            if (ssm_ok && wubu_ball_ssm_state_init(&sst, &scfg) != 0) ssm_ok = false;
            int ssm_rc = -1;
            if (ssm_ok) {
                WuBuBallSsmParams sp;
                for (size_t i = 0; i < D; i++) {
                    spb[0u * D + i] = lp[m->lo_ssm_contraction_w + i];
                    spb[1u * D + i] = lp[m->lo_ssm_contraction_b + i];
                    spb[2u * D + i] = lp[m->lo_ssm_decay_w + i];
                    spb[3u * D + i] = lp[m->lo_ssm_decay_b + i];
                    spb[4u * D + i] = lp[m->lo_ssm_gate_w + i];
                    spb[5u * D + i] = lp[m->lo_ssm_gate_b + i];
                    spb[6u * D + i] = lp[m->lo_ssm_in_w + i];
                    spb[7u * D + i] = lp[m->lo_ssm_in_b + i];
                }
                sp.contraction_w = spb + 0u * D;
                sp.contraction_b = spb + 1u * D;
                sp.decay_w       = spb + 2u * D;
                sp.decay_b       = spb + 3u * D;
                sp.gate_w        = spb + 4u * D;
                sp.gate_b        = spb + 5u * D;
                sp.in_w          = spb + 6u * D;
                sp.in_b          = spb + 7u * D;
                memcpy(sxd, xc, T * D * sizeof(double));
                if (cfg->nested_balls > 1u && m->lo_ssm_nested_curv != SIZE_MAX) {
                    uint32_t nb = cfg->nested_balls;
                    double curv[WUBU_BALL_SSM_MAX_NESTED];
                    double gate_n[WUBU_BALL_SSM_MAX_NESTED];
                    if (nb > WUBU_BALL_SSM_MAX_NESTED) nb = WUBU_BALL_SSM_MAX_NESTED;
                    if (wubu_ball_ssm_golden_chain(scfg.curvature, nb, curv, NULL) == 0) {
                        for (uint32_t k = 0; k < nb; k++) {
                            curv[k] *= exp(lp[m->lo_ssm_nested_curv + k]);
                            gate_n[k] = lp[m->lo_ssm_nested_gate + k];
                        }
                        WuBuBallSsmNested nested = { nb, curv, gate_n };
                        ssm_rc = wubu_ball_ssm_nested_forward(&scfg, &sp, &nested,
                                                              sxd, T, syd);
                    }
                } else {
                    ssm_rc = wubu_ball_ssm_forward_recurrent(&scfg, &sp, sxd, T,
                                                             &sst, syd);
                }
                if (ssm_rc == 0)
                    for (size_t i = 0; i < T * D; i++) x1[i] += syd[i];
            }
            if (ssm_ok) wubu_ball_ssm_state_free(&sst);
            free(spb); free(sxd); free(syd);
        }

        if (hyp_norm)
            w64_hyp_rmsnorm_fwd(x1, lp + m->lo_ln2, xn2, rr2, T, D, c, ball_limit);
        else
            w64_rmsnorm_fwd(x1, lp + m->lo_ln2, xn2, rr2, T, D);

        if (cfg->curv_moe_experts > 0u) {
            WuBuCurvMoECfg mc;
            wubu_curv_moe_cfg_default(&mc);
            const uint32_t E = cfg->curv_moe_experts;
            if (E > 0u && (F % (size_t)E) == 0u && m->lo_moe_proto != SIZE_MAX &&
                m->lo_moe_curv != SIZE_MAX) {
                WuBuCurvMoEParams mp;
                memset(&mp, 0, sizeof(mp));
                mc.n_experts = E;
                mc.top_k = E;
                mc.dim = (uint32_t)D;
                mc.hidden = (uint32_t)(F / (size_t)E);
                mc.euclid = cfg->curv_moe_euclid;
                mc.layer_curv = c;
                mc.curv_floor = layer_curvature_floor(cfg, (uint32_t)l);
                mc.ball_limit = ball_limit;
                mc.temperature = (double)cfg->curv_moe_temp;
                mc.balance = (double)cfg->curv_moe_balance;
                mc.eps = 1e-6;
                double aux = 0.0;
                int mrc = w64_curv_moe_forward(&mc,
                                               lp + m->lo_w_gate, lp + m->lo_w_up,
                                               lp + m->lo_w_down, lp + m->lo_moe_proto,
                                               lp + m->lo_moe_curv,
                                               x1, xn2, T, xnext, &aux);
                if (mrc == 0) {
                    moe_aux_loss += aux;
                    for (size_t i = 0; i < T * D; i++) xnext[i] = x1[i] + xnext[i];
                } else {
                    for (size_t i = 0; i < T * D; i++) xnext[i] = x1[i];
                }
            } else {
                for (size_t i = 0; i < T * D; i++) xnext[i] = x1[i];
            }
        } else {
            w64_gemm(T, F, D, xn2, lp + m->lo_w_gate, gate);
            w64_gemm(T, F, D, xn2, lp + m->lo_w_up, up);
            for (size_t i = 0; i < T * F; i++) mid[i] = gate[i] * sigmoid_d(gate[i]) * up[i];
            w64_gemm(T, D, F, mid, lp + m->lo_w_down, xnext);
            for (size_t i = 0; i < T * D; i++) xnext[i] = x1[i] + xnext[i];
        }
        if (wubu_curv_router_layer_offset(m) != SIZE_MAX) {
            curv_bal_loss += w64_curv_router_forward(m, lp, xnext, xn1, T, D, H, xnext);
        }
        if (transport_on && s + 1u < L) {
            const size_t p_prev = (s > 0u) ? wubu_phys_layer(cfg, s - 1u) : 0u;
            const size_t p_next = wubu_phys_layer(cfg, s + 1u);
            double c_from = c;
            if (wubu_layer_is_zero_shell(m, p) && s > 0u)
                c_from = wubu_layer_slot_curvature(m, p_prev, 0u, 0);
            double c_next = wubu_layer_slot_curvature(m, p_next, 0u, 0);
            if (wubu_layer_is_zero_shell(m, p_next)) c_next = c_from;
            for (size_t t = 0; t < T; t++) {
                double xd[512], yd[512];
                for (size_t j = 0; j < D; j++) xd[j] = xnext[t * D + j];
                (void)wubu_curvature_transport_fwd(c_from, c_next, xd, yd, ball_limit, D);
                for (size_t j = 0; j < D; j++) xnext[t * D + j] = yd[j];
            }
        }
        if (nest_on && s + 1u < L) {
            int skip_nest = 0;
            if (s + 2u == L)
                skip_nest = wubu_layer_is_zero_shell(m, (size_t)wubu_phys_layer(cfg, s + 1u));
            if (!skip_nest) {
                const double *nrot = lp + m->lo_nest_rot;
                const int nident = (cfg->nest_transition == 2u) ? 1 : 0;
                for (size_t t = 0; t < T; t++) {
                    double xin[512], xout[512];
                    for (size_t j = 0; j < D; j++) xin[j] = xnext[t * D + j];
                    w64_nest_rot_forward((int)D, nrot, xin, xout, nident);
                    for (size_t j = 0; j < D; j++) xnext[t * D + j] = xout[j];
                }
            }
        }
        memcpy(x, xnext, T * D * sizeof(double));
    }

    double total_all = 0.0;
    if (ok) {
        double *xf = (double *)malloc(T * D * sizeof(double));
        if (ok) {
            const double c0 = wubu_layer_curvature(m, 0u);
            if (hyp_norm)
                w64_hyp_rmsnorm_fwd(x, P + m->off_ln_f, xf, NULL, T, D, c0, ball_limit);
            else
                w64_rmsnorm_fwd(x, P + m->off_ln_f, xf, NULL, T, D);
            const double softcap = (cfg->logit_softcap > 0.0f) ? (double)cfg->logit_softcap : 0.0;
            const double zl = (cfg->z_loss > 0.0f) ? (double)cfg->z_loss : 0.0;
            double tail = w64_tail_loss(m, P, xf, T, tokens, softcap, zl);
            double bflow = 0.0, entail = 0.0;
            if (cfg->ball_flow_weight > 0.0f && m->off_flow_w != SIZE_MAX) {
                double off = 0.0;
                uint64_t fseed = (uint64_t)m->step * 0x9E3779B97F4A7C15ULL +
                                 0xBF58476D1CE4E5B9ULL;
                double fl = w64_ball_flow_loss(P + m->off_flow_w, P + m->off_flow_b,
                                               P + m->off_flow_wt, xf, T, D,
                                               wubu_layer_curvature(m, 0u),
                                               (double)cfg->ball_flow_noise, fseed,
                                               (int)cfg->ball_flow_steps, &off);
                if (isfinite(fl) && off <= 1e-6) bflow = (double)cfg->ball_flow_weight * fl;
            }
            if (cfg->entail_cone_weight > 0.0f && T >= 2u)
                entail = w64_entail_cone_loss(m, tokens, T, xf, wubu_layer_curvature(m, 0u));
            total_all = tail / (double)T + conf_reg_loss + curv_bal_loss + moe_aux_loss +
                        bflow + entail;
        }
        free(xf);
    }

    free(P); free(x); free(xn1); free(rr1); free(cz); free(xc); free(u); free(a);
    free(h); free(y); free(x1); free(xn2); free(rr2); free(gate); free(up);
    free(mid); free(xnext); free(dtmp_out); free(d_kraw); free(d_qraw);
    free(d_v); free(d_alpha); free(d_beta); free(d_tmp_o); free(d_o);
    free(attn_out); free(ssm_out);
    if (doc_reset_mask && doc_reset_mask != doc_reset_stack) free(doc_reset_mask);
    return ok ? total_all : NAN;
}
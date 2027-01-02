#include "wubu_mp2s.h"
#include "wubu_opt.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct WuBuMp2sMat {
    size_t   dout;
    size_t   din;
    size_t   n;
    double  *cin;
    double  *lout;
    double  *raw_cin;
    double  *raw_lout;
    double  *pl;
    double  *pr;
    double  *bt;
    uint64_t tok_c;
    uint64_t tok_l;
    bool     have_ema;
    bool     have_pl;
    bool     have_pr;
};

struct WuBuMp2sState {
    size_t          n_layers;
    size_t          d_model;
    size_t          d_ff;
    WuBuMp2sMat    *mats;
    pthread_mutex_t lock;
};

static void mp2s_dims(size_t D, size_t F, int kind, size_t *dout, size_t *din)
{
    switch (kind) {
        case WUBU_MP2S_W_IN:
        case WUBU_MP2S_W_DECAY:
        case WUBU_MP2S_W_OUT:  *dout = D; *din = D; break;
        case WUBU_MP2S_W_GATE:
        case WUBU_MP2S_W_UP:   *dout = F; *din = D; break;
        case WUBU_MP2S_W_DOWN: *dout = D; *din = F; break;
        default:               *dout = 0; *din = 0; break;
    }
}

static double *mp2s_alloc(size_t n)
{
    if (n == 0u || n > SIZE_MAX / sizeof(double)) return NULL;
    return (double *)calloc(n, sizeof(double));
}

static void mp2s_dgemm(const double *A, const double *B, double *C,
                       size_t m, size_t k, size_t n)
{
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            double acc = 0.0;
            for (size_t l = 0; l < k; l++) acc += A[i * k + l] * B[l * n + j];
            C[i * n + j] = acc;
        }
    }
}

void wubu_mp2s_cfg_default(WuBuMp2sCfg *cfg)
{
    if (!cfg) return;
    cfg->beta_c = 0.92;
    cfg->lambda_c = 0.10;
    cfg->mu = 0.95;
    cfg->c_rms = 0.45;
    cfg->lambda_wd = 0.01;
    cfg->refresh_every = 4;
    cfg->inv_iters = 0;
    cfg->inv_tol = 1e-9;
    cfg->polar_steps = 5;
    cfg->plain_lr = 0.0;
}

WuBuMp2sState *wubu_mp2s_state_create(size_t n_layers, size_t d_model, size_t d_ff)
{
    if (n_layers == 0u || d_model == 0u || d_ff == 0u) return NULL;
    if (n_layers > SIZE_MAX / (size_t)WUBU_MP2S_N_MATS) return NULL;
    WuBuMp2sState *st = (WuBuMp2sState *)calloc(1u, sizeof(WuBuMp2sState));
    if (!st) return NULL;
    st->n_layers = n_layers;
    st->d_model = d_model;
    st->d_ff = d_ff;
    if (pthread_mutex_init(&st->lock, NULL) != 0) {
        free(st);
        return NULL;
    }
    size_t nmats = n_layers * (size_t)WUBU_MP2S_N_MATS;
    st->mats = (WuBuMp2sMat *)calloc(nmats, sizeof(WuBuMp2sMat));
    if (!st->mats) {
        pthread_mutex_destroy(&st->lock);
        free(st);
        return NULL;
    }
    for (size_t l = 0; l < n_layers; l++) {
        for (int k = 0; k < WUBU_MP2S_N_MATS; k++) {
            WuBuMp2sMat *m = &st->mats[l * (size_t)WUBU_MP2S_N_MATS + (size_t)k];
            size_t dout = 0, din = 0;
            mp2s_dims(d_model, d_ff, k, &dout, &din);
            m->dout = dout;
            m->din = din;
            if (dout > SIZE_MAX / din) goto fail;
            m->n = dout * din;
            m->cin = mp2s_alloc(din * din);
            m->lout = mp2s_alloc(dout * dout);
            m->raw_cin = mp2s_alloc(din * din);
            m->raw_lout = mp2s_alloc(dout * dout);
            m->pl = mp2s_alloc(din * din);
            m->pr = mp2s_alloc(dout * dout);
            m->bt = mp2s_alloc(m->n);
            if (!m->cin || !m->lout || !m->raw_cin || !m->raw_lout ||
                !m->pl || !m->pr || !m->bt) goto fail;
            for (size_t i = 0; i < din; i++) m->pl[i * din + i] = 1.0;
            for (size_t i = 0; i < dout; i++) m->pr[i * dout + i] = 1.0;
        }
    }
    return st;

fail:
    wubu_mp2s_state_destroy(st);
    return NULL;
}

void wubu_mp2s_state_destroy(WuBuMp2sState *st)
{
    if (!st) return;
    if (st->mats) {
        for (size_t l = 0; l < st->n_layers; l++) {
            for (int k = 0; k < WUBU_MP2S_N_MATS; k++) {
                WuBuMp2sMat *m = &st->mats[l * (size_t)WUBU_MP2S_N_MATS + (size_t)k];
                free(m->cin); free(m->lout);
                free(m->raw_cin); free(m->raw_lout);
                free(m->pl); free(m->pr); free(m->bt);
            }
        }
        free(st->mats);
    }
    pthread_mutex_destroy(&st->lock);
    free(st);
}

size_t wubu_mp2s_state_bytes(const WuBuMp2sState *st)
{
    if (!st || !st->mats) return 0u;
    size_t bytes = sizeof(*st);
    for (size_t l = 0; l < st->n_layers; l++) {
        for (int k = 0; k < WUBU_MP2S_N_MATS; k++) {
            const WuBuMp2sMat *m = &st->mats[l * (size_t)WUBU_MP2S_N_MATS + (size_t)k];
            bytes += sizeof(*m);
            bytes += (2u * m->din * m->din + 2u * m->dout * m->dout + m->n) * sizeof(double);
        }
    }
    return bytes;
}

void wubu_mp2s_observe_cin(WuBuMp2sState *st, size_t layer, int kind,
                           const float *X, size_t n_tokens, size_t din)
{
    if (!st || !st->mats || !X || n_tokens == 0u) return;
    if (layer >= st->n_layers || kind < 0 || kind >= WUBU_MP2S_N_MATS) return;
    WuBuMp2sMat *m = &st->mats[layer * (size_t)WUBU_MP2S_N_MATS + (size_t)kind];
    if (din != m->din || m->din == 0u) return;
    double *tmp = mp2s_alloc(m->din * m->din);
    if (!tmp) return;
    for (size_t t = 0; t < n_tokens; t++) {
        const float *x = X + t * m->din;
        for (size_t i = 0; i < m->din; i++) {
            double xi = (double)x[i];
            if (!isfinite(xi) || xi == 0.0) continue;
            double *row = tmp + i * m->din;
            for (size_t j = 0; j <= i; j++) row[j] += xi * (double)x[j];
        }
    }
    pthread_mutex_lock(&st->lock);
    for (size_t i = 0; i < m->din; i++) {
        for (size_t j = 0; j <= i; j++) {
            double v = tmp[i * m->din + j];
            m->raw_cin[i * m->din + j] += v;
            if (j != i) m->raw_cin[j * m->din + i] += v;
        }
    }
    m->tok_c += (uint64_t)n_tokens;
    pthread_mutex_unlock(&st->lock);
    free(tmp);
}

void wubu_mp2s_observe_lout(WuBuMp2sState *st, size_t layer, int kind,
                            const float *GY, size_t n_tokens, size_t dout)
{
    if (!st || !st->mats || !GY || n_tokens == 0u) return;
    if (layer >= st->n_layers || kind < 0 || kind >= WUBU_MP2S_N_MATS) return;
    WuBuMp2sMat *m = &st->mats[layer * (size_t)WUBU_MP2S_N_MATS + (size_t)kind];
    if (dout != m->dout || m->dout == 0u) return;
    double *tmp = mp2s_alloc(m->dout * m->dout);
    if (!tmp) return;
    for (size_t t = 0; t < n_tokens; t++) {
        const float *g = GY + t * m->dout;
        for (size_t i = 0; i < m->dout; i++) {
            double gi = (double)g[i];
            if (!isfinite(gi) || gi == 0.0) continue;
            double *row = tmp + i * m->dout;
            for (size_t j = 0; j <= i; j++) row[j] += gi * (double)g[j];
        }
    }
    pthread_mutex_lock(&st->lock);
    for (size_t i = 0; i < m->dout; i++) {
        for (size_t j = 0; j <= i; j++) {
            double v = tmp[i * m->dout + j];
            m->raw_lout[i * m->dout + j] += v;
            if (j != i) m->raw_lout[j * m->dout + i] += v;
        }
    }
    m->tok_l += (uint64_t)n_tokens;
    pthread_mutex_unlock(&st->lock);
    free(tmp);
}

int wubu_mp2s_precond_ready(const WuBuMp2sState *st, size_t layer, int kind)
{
    if (!st || !st->mats || layer >= st->n_layers ||
        kind < 0 || kind >= WUBU_MP2S_N_MATS) return 0;
    const WuBuMp2sMat *m = &st->mats[layer * (size_t)WUBU_MP2S_N_MATS + (size_t)kind];
    return (m->have_pl && m->have_pr) ? 1 : 0;
}

static int mp2s_build_hat(const double *ema, size_t dim, double nu,
                          double lambda, double *out)
{
    if (!ema || !out || dim == 0u) return -1;
    double tr = 0.0;
    for (size_t i = 0; i < dim; i++) tr += ema[i * dim + i];
    double tau = (nu / (double)dim) * tr;
    if (!(tau > 1e-24) || !isfinite(tau)) tau = 1e-24;
    double scale = (1.0 - lambda) * nu / tau;
    for (size_t i = 0; i < dim; i++) {
        for (size_t j = 0; j < dim; j++) {
            double v = scale * ema[i * dim + j];
            if (i == j) v += lambda;
            if (!isfinite(v)) return -1;
            out[i * dim + j] = v;
        }
    }
    return 0;
}

static int mp2s_refresh_precond(WuBuMp2sMat *m, double nu, const WuBuMp2sCfg *cfg)
{
    double *chat = mp2s_alloc(m->din * m->din);
    double *lhat = mp2s_alloc(m->dout * m->dout);
    if (!chat || !lhat) { free(chat); free(lhat); return -1; }
    int rc = 0;
    if (mp2s_build_hat(m->cin, m->din, nu, cfg->lambda_c, chat) != 0 ||
        wubu_ns_inv_sqrt(chat, m->din, m->pl, cfg->inv_iters, cfg->inv_tol) != 0) {
        for (size_t i = 0; i < m->din; i++)
            for (size_t j = 0; j < m->din; j++)
                m->pl[i * m->din + j] = (i == j) ? 1.0 : 0.0;
        rc--;
    }
    if (mp2s_build_hat(m->lout, m->dout, nu, cfg->lambda_c, lhat) != 0 ||
        wubu_ns_inv_sqrt(lhat, m->dout, m->pr, cfg->inv_iters, cfg->inv_tol) != 0) {
        for (size_t i = 0; i < m->dout; i++)
            for (size_t j = 0; j < m->dout; j++)
                m->pr[i * m->dout + j] = (i == j) ? 1.0 : 0.0;
        rc--;
    }
    m->have_pl = true;
    m->have_pr = true;
    free(chat);
    free(lhat);
    return (rc == 0) ? 0 : -1;
}

int wubu_mp2s_step(WuBuMp2sState *st, size_t layer, int kind,
                   float *W, const double *G, double clip_scale,
                   double lr, double weight_decay, uint64_t step,
                   const WuBuMp2sCfg *cfg)
{
    if (!st || !st->mats || !W || !G || !cfg) return -1;
    if (layer >= st->n_layers || kind < 0 || kind >= WUBU_MP2S_N_MATS) return -1;
    if (!isfinite(lr) || !isfinite(weight_decay)) return -1;
    WuBuMp2sMat *m = &st->mats[layer * (size_t)WUBU_MP2S_N_MATS + (size_t)kind];
    const size_t dout = m->dout, din = m->din, n = m->n;
    if (dout == 0u || din == 0u || n == 0u) return -1;

    double sg = clip_scale;
    if (!isfinite(sg) || sg < 0.0) sg = 0.0;
    if (sg > 1.0) sg = 1.0;
    double mu = cfg->mu;
    if (!isfinite(mu) || mu < 0.0 || mu >= 1.0) mu = 0.95;
    double beta = cfg->beta_c;
    if (!isfinite(beta) || beta < 0.0 || beta >= 1.0) beta = 0.92;
    double lambda_c = cfg->lambda_c;
    if (!isfinite(lambda_c) || lambda_c < 0.0 || lambda_c > 0.9) lambda_c = 0.10;
    WuBuMp2sCfg use = *cfg;
    use.beta_c = beta;
    use.lambda_c = lambda_c;

    /* Nesterov momentum: B_t = mu B_{t-1} + sg G_t, M_t = mu B_t + sg G_t */
    for (size_t i = 0; i < n; i++) {
        double g = (double)G[i] * sg;
        double b = mu * m->bt[i] + g;
        if (!isfinite(b)) { b = g; }
        m->bt[i] = b;
    }

    /* EMA of raw second moments for this step. */
    uint64_t tok_c = 0, tok_l = 0;
    pthread_mutex_lock(&st->lock);
    tok_c = m->tok_c;
    tok_l = m->tok_l;
    if (tok_c > 0u && tok_l > 0u) {
        double invc = 1.0 / (double)tok_c;
        double invl = 1.0 / (double)tok_l;
        double sg2 = sg * sg;
        for (size_t i = 0; i < din * din; i++) {
            m->cin[i] = beta * m->cin[i] + (1.0 - beta) * (m->raw_cin[i] * invc);
            m->raw_cin[i] = 0.0;
        }
        for (size_t i = 0; i < dout * dout; i++) {
            m->lout[i] = beta * m->lout[i] + (1.0 - beta) * sg2 * (m->raw_lout[i] * invl);
            m->raw_lout[i] = 0.0;
        }
        m->tok_c = 0u;
        m->tok_l = 0u;
        m->have_ema = true;
    }
    pthread_mutex_unlock(&st->lock);

    double t_eff = (step == 0u) ? 1.0 : (double)step;
    double nu = 1.0 / (1.0 - pow(beta, t_eff));
    if (!isfinite(nu) || !(nu > 0.0)) nu = 1.0;

    int refresh = (step <= 1u) || (cfg->refresh_every > 0 &&
                  (((step - 1u) % (uint64_t)cfg->refresh_every) == 0u));
    if (m->have_ema && refresh) {
        (void)mp2s_refresh_precond(m, nu, &use);
    } else if (!m->have_pl || !m->have_pr) {
        for (size_t i = 0; i < din; i++)
            for (size_t j = 0; j < din; j++)
                m->pl[i * din + j] = (i == j) ? 1.0 : 0.0;
        for (size_t i = 0; i < dout; i++)
            for (size_t j = 0; j < dout; j++)
                m->pr[i * dout + j] = (i == j) ? 1.0 : 0.0;
        m->have_pl = true;
        m->have_pr = true;
    }

    double *mp = (double *)malloc(n * sizeof(double));
    double *tmp = (double *)malloc(n * sizeof(double));
    double *x0 = (double *)malloc(n * sizeof(double));
    double *q = (double *)malloc(n * sizeof(double));
    double *ut = (double *)malloc(n * sizeof(double));
    float  *xf = (float *)malloc(n * sizeof(float));
    double *qf = (double *)malloc(n * sizeof(double));
    if (!mp || !tmp || !x0 || !q || !ut || !xf || !qf) {
        free(mp); free(tmp); free(x0); free(q); free(ut); free(xf); free(qf);
        return -2;
    }

    /* M_paper (din x dout) = transpose(M_stored). */
    for (size_t j = 0; j < dout; j++) {
        for (size_t i = 0; i < din; i++) {
            mp[i * dout + j] = mu * m->bt[j * din + i] + sg * (double)G[j * din + i];
        }
    }
    /* X0 = PL * M_paper * PR */
    mp2s_dgemm(m->pl, mp, tmp, din, din, dout);
    mp2s_dgemm(tmp, m->pr, x0, din, dout, dout);
    double x0n2 = 0.0;
    for (size_t i = 0; i < n; i++) x0n2 += x0[i] * x0[i];
    double inv_x0 = 1.0 / (sqrt(x0n2) + 1e-7);
    int finite = 1;
    for (size_t i = 0; i < n; i++) {
        double v = x0[i] * inv_x0;
        xf[i] = (float)v;
        if (!isfinite(v)) finite = 0;
    }
    if (!finite) {
        free(mp); free(tmp); free(x0); free(q); free(ut); free(xf); free(qf);
        return -3;
    }
    int psteps = (cfg->polar_steps > 0) ? cfg->polar_steps : 5;
    if (wubu_newton_schulz5(xf, din, dout, psteps, 3.4445, -4.7750, 2.0315, 1e-7) != 0) {
        free(mp); free(tmp); free(x0); free(q); free(ut); free(xf); free(qf);
        return -4;
    }
    for (size_t i = 0; i < n; i++) {
        q[i] = (double)xf[i];
        if (!isfinite(q[i])) finite = 0;
    }
    if (!finite) {
        free(mp); free(tmp); free(x0); free(q); free(ut); free(xf); free(qf);
        return -3;
    }
    /* Ut = PL * Q * PR */
    mp2s_dgemm(m->pl, q, tmp, din, din, dout);
    mp2s_dgemm(tmp, m->pr, ut, din, dout, dout);
    double qn2 = 0.0, utn2 = 0.0;
    for (size_t i = 0; i < n; i++) { qn2 += q[i] * q[i]; utn2 += ut[i] * ut[i]; }
    double uhat_scale = sqrt(qn2) / (sqrt(utn2) + 1e-7);
    if (!isfinite(uhat_scale)) uhat_scale = 1.0;

    /* W_{t+1} = (1 - lr*lambda_wd) W_t - lr * c_rms * sqrt(max(din,dout)) * Uhat */
    double c_rms = (cfg->c_rms > 0.0 && isfinite(cfg->c_rms)) ? cfg->c_rms : 0.45;
    double dim_scale = sqrt((double)(dout > din ? dout : din));
    double mult = lr * c_rms * dim_scale;
    double wd_factor = 1.0 - lr * weight_decay;
    for (size_t j = 0; j < dout; j++) {
        for (size_t i = 0; i < din; i++) {
            size_t sidx = j * din + i;
            double upd = uhat_scale * ut[i * dout + j];
            double w = (double)W[sidx] * wd_factor - mult * upd;
            if (!isfinite(w)) w = (double)W[sidx];
            W[sidx] = (float)w;
        }
    }
    free(mp); free(tmp); free(x0); free(q); free(ut); free(xf); free(qf);
    (void)qf;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Deterministic unit / finite-difference gate                               */
/* ------------------------------------------------------------------------- */

static double mp2s_rand(uint64_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return ((double)(*s >> 11) / 9007199254740992.0) * 2.0 - 1.0;
}

static double mp2s_rel(double ref, double got, double atol, double rtol)
{
    double d = fabs(ref - got);
    double scale = fabs(ref);
    return d <= atol + rtol * scale;
}

static void mp2s_gram_schmidt(double *A, size_t rows, size_t cols)
{
    for (size_t j = 0; j < cols; j++) {
        for (size_t k = 0; k < j; k++) {
            double d = 0.0;
            for (size_t i = 0; i < rows; i++) d += A[i * cols + j] * A[i * cols + k];
            for (size_t i = 0; i < rows; i++) A[i * cols + j] -= d * A[i * cols + k];
        }
        double nn = 0.0;
        for (size_t i = 0; i < rows; i++) nn += A[i * cols + j] * A[i * cols + j];
        nn = sqrt(nn);
        if (nn < 1e-12) nn = 1.0;
        for (size_t i = 0; i < rows; i++) A[i * cols + j] /= nn;
    }
}

static int mp2s_polar_gate_shape(size_t R, size_t C)
{
    size_t n = R * C;
    size_t k = (R < C) ? R : C;
    double *U = (double *)calloc(R * k, sizeof(double));
    double *V = (double *)calloc(C * k, sizeof(double));
    float *G = (float *)malloc(n * sizeof(float));
    float *Q5 = (float *)malloc(n * sizeof(float));
    float *QE = (float *)malloc(n * sizeof(float));
    double *Q0 = (double *)calloc(n, sizeof(double));
    if (!U || !V || !G || !Q5 || !QE || !Q0) {
        free(U); free(V); free(G); free(Q5); free(QE); free(Q0);
        return 1;
    }
    uint64_t rng = 0x900D + (uint64_t)R * 131u + (uint64_t)C;
    for (size_t i = 0; i < R * k; i++) U[i] = mp2s_rand(&rng);
    for (size_t i = 0; i < C * k; i++) V[i] = mp2s_rand(&rng);
    mp2s_gram_schmidt(U, R, k);
    mp2s_gram_schmidt(V, C, k);
    int bad = 0;
    for (size_t i = 0; i < R; i++) {
        for (size_t j = 0; j < C; j++) {
            double s = 0.0;
            for (size_t t = 0; t < k; t++) {
                /* singular values in [0.5, 1.0] (quintic minimax range) */
                double sv = 0.5 + 0.5 * ((double)t + 1.0) / (double)k;
                s += U[i * k + t] * sv * V[j * k + t];
            }
            G[i * C + j] = (float)s;
            Q5[i * C + j] = (float)s;
            QE[i * C + j] = (float)s;
            double p = 0.0;
            for (size_t t = 0; t < k; t++) p += U[i * k + t] * V[j * k + t];
            Q0[i * C + j] = p;
        }
    }
    if (wubu_newton_schulz5(Q5, R, C, 5, 3.4445, -4.7750, 2.0315, 1e-7) != 0) bad++;
    if (wubu_newton_schulz_polar_express(QE, R, C, 5, 1e-7) != 0) bad++;
    double e5 = 0.0, ee = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d5 = (double)Q5[i] - Q0[i];
        double de = (double)QE[i] - Q0[i];
        e5 += d5 * d5;
        ee += de * de;
    }
    if (sqrt(e5 / (double)n) > 0.15) bad++;
    if (sqrt(ee / (double)n) > 0.15) bad++;
    free(U); free(V); free(G); free(Q5); free(QE); free(Q0);
    return bad;
}

int wubu_mp2s_unit_gate(char *err, size_t err_cap)
{
    int failures = 0;
    if (err && err_cap) err[0] = '\0';

    /* 1. NS inverse sqrt against known SPD (diagonal + random) */
    {
        const size_t n = 6u;
        double A[36], P[36], AP[36], PAP[36];
        const double dg[6] = { 0.25, 1.0, 2.25, 4.0, 9.0, 16.0 };
        memset(A, 0, sizeof(A));
        for (size_t i = 0; i < n; i++) A[i * n + i] = dg[i];
        if (wubu_ns_inv_sqrt(A, n, P, 0, 1e-13) != 0) failures++;
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double ref = (i == j) ? 1.0 / sqrt(dg[i]) : 0.0;
                if (!mp2s_rel(ref, P[i * n + j], 1e-5, 1e-5)) failures++;
            }
        double M[36];
        uint64_t rng = 0x1234ABCDULL;
        for (size_t i = 0; i < 36; i++) M[i] = mp2s_rand(&rng);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double s = 0.0;
                for (size_t k = 0; k < n; k++) s += M[k * n + i] * M[k * n + j];
                A[i * n + j] = s + ((i == j) ? 0.1 : 0.0);
            }
        if (wubu_ns_inv_sqrt(A, n, P, 0, 1e-13) != 0) failures++;
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double s = 0.0;
                for (size_t k = 0; k < n; k++) s += P[i * n + k] * A[k * n + j];
                AP[i * n + j] = s;
            }
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double s = 0.0;
                for (size_t k = 0; k < n; k++) s += AP[i * n + k] * P[k * n + j];
                PAP[i * n + j] = s;
                if (!mp2s_rel((i == j) ? 1.0 : 0.0, PAP[i * n + j], 1e-5, 1e-5))
                    failures++;
            }
        /* fail-closed */
        if (wubu_ns_inv_sqrt(NULL, n, P, 0, 1e-9) != -1) failures++;
        if (wubu_ns_inv_sqrt(A, 0u, P, 0, 1e-9) != -1) failures++;
        if (wubu_ns_inv_sqrt(A, n, NULL, 0, 1e-9) != -1) failures++;
        double Z[36];
        memset(Z, 0, sizeof(Z));
        if (wubu_ns_inv_sqrt(Z, n, P, 0, 1e-9) != -1) failures++;
        double N[36];
        memcpy(N, A, sizeof(A));
        N[2] = NAN;
        if (wubu_ns_inv_sqrt(N, n, P, 0, 1e-9) != -1) failures++;
        double Y[36];
        memset(Y, 0, sizeof(Y));
        for (size_t i = 0; i < n; i++) Y[i * n + i] = 1.0;
        Y[1] = 1.0;
        if (wubu_ns_inv_sqrt(Y, n, P, 0, 1e-9) != -1) failures++;
    }

    /* 2. polar5 and polar_ex against known polar factors (controlled spectrum) */
    {
        failures += mp2s_polar_gate_shape(8u, 8u);
        failures += mp2s_polar_gate_shape(6u, 12u);
        failures += mp2s_polar_gate_shape(12u, 6u);
        float bad[4] = { 1, 2, 3, 4 };
        if (wubu_newton_schulz5(NULL, 2u, 2u, 5, 3.4445, -4.7750, 2.0315, 1e-7) != -1)
            failures++;
        if (wubu_newton_schulz5(bad, 0u, 2u, 5, 3.4445, -4.7750, 2.0315, 1e-7) != -1)
            failures++;
        if (wubu_newton_schulz5(bad, SIZE_MAX, 2u, 5, 3.4445, -4.7750, 2.0315, 1e-7) != -1)
            failures++;
        if (wubu_newton_schulz_polar_express(NULL, 2u, 2u, 5, 1e-7) != -1) failures++;
        if (wubu_newton_schulz_polar_express(bad, 0u, 2u, 5, 1e-7) != -1) failures++;
        /* duplicate / degenerate matrix must not produce NaN */
        float dup[16];
        for (size_t i = 0; i < 16; i++) dup[i] = (float)((i % 4) + 1);
        if (wubu_newton_schulz5(dup, 4u, 4u, 5, 3.4445, -4.7750, 2.0315, 1e-7) != 0)
            failures++;
        for (size_t i = 0; i < 16; i++) if (!isfinite(dup[i])) failures++;
    }

    /* 3. MP-2S determinism: identical state + inputs -> bitwise identical W */
    {
        WuBuMp2sState *st1 = wubu_mp2s_state_create(1u, 8u, 16u);
        WuBuMp2sState *st2 = wubu_mp2s_state_create(1u, 8u, 16u);
        if (!st1 || !st2) {
            failures++;
        } else {
            float W1[64], W2[64];
            double G[64];
            uint64_t rng = 0x55AA55AAULL;
            for (size_t i = 0; i < 64; i++) {
                W1[i] = (float)mp2s_rand(&rng);
                W2[i] = W1[i];
                G[i] = mp2s_rand(&rng) * 0.1;
            }
            float X[64 * 8], GY[64 * 8];
            for (size_t i = 0; i < 64 * 8; i++) {
                X[i] = (float)mp2s_rand(&rng) * 0.5f;
                GY[i] = (float)mp2s_rand(&rng) * 0.5f;
            }
            for (int rep = 0; rep < 2; rep++) {
                wubu_mp2s_observe_cin(st1, 0, WUBU_MP2S_W_IN, X, 64, 8);
                wubu_mp2s_observe_lout(st1, 0, WUBU_MP2S_W_IN, GY, 64, 8);
                wubu_mp2s_observe_cin(st2, 0, WUBU_MP2S_W_IN, X, 64, 8);
                wubu_mp2s_observe_lout(st2, 0, WUBU_MP2S_W_IN, GY, 64, 8);
                WuBuMp2sCfg cfg;
                wubu_mp2s_cfg_default(&cfg);
                if (wubu_mp2s_step(st1, 0, WUBU_MP2S_W_IN, W1, G, 1.0, 0.02, 0.01, (uint64_t)(rep + 1), &cfg) != 0)
                    failures++;
                if (wubu_mp2s_step(st2, 0, WUBU_MP2S_W_IN, W2, G, 1.0, 0.02, 0.01, (uint64_t)(rep + 1), &cfg) != 0)
                    failures++;
            }
            if (!wubu_mp2s_precond_ready(st1, 0, WUBU_MP2S_W_IN)) failures++;
            for (size_t i = 0; i < 64; i++) {
                if (memcmp(&W1[i], &W2[i], sizeof(float)) != 0) { failures++; break; }
                if (!isfinite(W1[i])) { failures++; break; }
            }
        }
        wubu_mp2s_state_destroy(st1);
        wubu_mp2s_state_destroy(st2);
    }

    if (err && err_cap && failures > 0) {
        snprintf(err, err_cap, "mp2s unit gate failures=%d", failures);
    }
    return (failures == 0) ? 0 : -1;
}

size_t wubu_mp2s_state_blob_bytes(const WuBuMp2sState *st)
{
    if (!st) return 0;
    size_t n = 32u;
    for (size_t i = 0; i < st->n_layers * (size_t)WUBU_MP2S_N_MATS; i++) {
        const WuBuMp2sMat *m = &st->mats[i];
        n += 32u;
        n += (m->din * m->din) * sizeof(double) * 3u; /* cin, raw_cin, pl */
        n += (m->dout * m->dout) * sizeof(double) * 3u; /* lout, raw_lout, pr */
        n += m->n * sizeof(double);
    }
    return n;
}

static void mp2s_put_u64(uint8_t **p, uint64_t v)
{
    memcpy(*p, &v, 8);
    *p += 8;
}
static uint64_t mp2s_get_u64(const uint8_t **p)
{
    uint64_t v = 0;
    memcpy(&v, *p, 8);
    *p += 8;
    return v;
}
static void mp2s_put_d(uint8_t **p, const double *src, size_t n)
{
    if (n && src) memcpy(*p, src, n * sizeof(double));
    *p += n * sizeof(double);
}
static void mp2s_get_d(const uint8_t **p, double *dst, size_t n)
{
    if (n && dst) memcpy(dst, *p, n * sizeof(double));
    *p += n * sizeof(double);
}

int wubu_mp2s_state_export(const WuBuMp2sState *st, uint8_t *buf, size_t cap, size_t *written)
{
    if (!st || !buf) return -1;
    size_t need = wubu_mp2s_state_blob_bytes(st);
    if (cap < need) return -1;
    uint8_t *p = buf;
    mp2s_put_u64(&p, 0x4d50325353544154ULL);
    mp2s_put_u64(&p, st->n_layers);
    mp2s_put_u64(&p, st->d_model);
    mp2s_put_u64(&p, st->d_ff);
    for (size_t i = 0; i < st->n_layers * (size_t)WUBU_MP2S_N_MATS; i++) {
        const WuBuMp2sMat *m = &st->mats[i];
        mp2s_put_u64(&p, m->tok_c);
        mp2s_put_u64(&p, m->tok_l);
        mp2s_put_u64(&p, (uint64_t)m->have_ema | ((uint64_t)m->have_pl << 1) | ((uint64_t)m->have_pr << 2));
        mp2s_put_u64(&p, m->n);
        mp2s_put_d(&p, m->cin, m->din * m->din);
        mp2s_put_d(&p, m->raw_cin, m->din * m->din);
        mp2s_put_d(&p, m->pr, m->dout * m->dout);
        mp2s_put_d(&p, m->lout, m->dout * m->dout);
        mp2s_put_d(&p, m->raw_lout, m->dout * m->dout);
        mp2s_put_d(&p, m->pl, m->din * m->din);
        mp2s_put_d(&p, m->bt, m->n);
    }
    if (written) *written = (size_t)(p - buf);
    return 0;
}

int wubu_mp2s_state_import(WuBuMp2sState *st, const uint8_t *buf, size_t len)
{
    if (!st || !buf || len < 32u) return -1;
    const uint8_t *p = buf;
    if (mp2s_get_u64(&p) != 0x4d50325353544154ULL) return -1;
    if (mp2s_get_u64(&p) != st->n_layers) return -1;
    if (mp2s_get_u64(&p) != st->d_model) return -1;
    if (mp2s_get_u64(&p) != st->d_ff) return -1;
    for (size_t i = 0; i < st->n_layers * (size_t)WUBU_MP2S_N_MATS; i++) {
        WuBuMp2sMat *m = &st->mats[i];
        m->tok_c = mp2s_get_u64(&p);
        m->tok_l = mp2s_get_u64(&p);
        uint64_t flags = mp2s_get_u64(&p);
        m->have_ema = (flags & 1u) != 0u;
        m->have_pl = (flags & 2u) != 0u;
        m->have_pr = (flags & 4u) != 0u;
        uint64_t n = mp2s_get_u64(&p);
        if (n != m->n) return -1;
        mp2s_get_d(&p, m->cin, m->din * m->din);
        mp2s_get_d(&p, m->raw_cin, m->din * m->din);
        mp2s_get_d(&p, m->pr, m->dout * m->dout);
        mp2s_get_d(&p, m->lout, m->dout * m->dout);
        mp2s_get_d(&p, m->raw_lout, m->dout * m->dout);
        mp2s_get_d(&p, m->pl, m->din * m->din);
        mp2s_get_d(&p, m->bt, m->n);
        if ((size_t)(p - buf) > len) return -1;
    }
    return 0;
}

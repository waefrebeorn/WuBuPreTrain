/*
 * test_wubu_gpu_muon_parity.c -- host gate tying the GPU backend model step
 * to the production Muon / Riemannian-Muon optimizers.
 *
 * The legacy GPU step ignored cfg.opt_type and always applied AdamW. This
 * test drives real wubu_gpu_model_train_step updates on a tiny model with
 * opt_type = muon and opt_type = riemann-muon, checks the updated tracked
 * matrix parameters against an independent reference of the production Muon
 * rule (Nesterov momentum + Newton-Schulz orthogonalization with the config's
 * coefficients), and checks the result differs from the AdamW update by more
 * than tolerance so the old hardwired-AdamW behavior fails the gate.
 *
 * This is a host-only check of the CPU fallback dispatch path: no CUDA/HIP
 * device is launched here.
 */
#include "../src/wubu_gpu_backend.h"
#include "wubu_riemann_opt.h"
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

#define PARITY_TOL   2e-5
#define SEPARATION_TOL 1e-3

typedef struct {
    const char *name;
    size_t off;
    size_t rows;
    size_t cols;
} TrackedMat;

static WuBuConfig tiny_cfg(uint32_t opt_type)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u;
    cfg.d_model = 16u;
    cfg.n_heads = 4u;
    cfg.d_ff = 32u;
    cfg.ctx_len = 32u;
    cfg.opt_type = opt_type;
    return cfg;
}

static uint8_t *make_tokens(size_t n_tokens, uint64_t seed)
{
    uint8_t *tokens = (uint8_t *)malloc(n_tokens);
    if (!tokens) return NULL;
    uint64_t rng = seed;
    for (size_t i = 0u; i < n_tokens; i++) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        tokens[i] = (uint8_t)(32u + (rng % 95u));
    }
    return tokens;
}

/* Independent double-precision Newton-Schulz quintic iteration matching the
 * production Muon rule: Frobenius-norm pre-scaling, transposition for
 * rows > cols, and the orthogonality early exit. */
static void ns5_ref(double *G, size_t rows, size_t cols, int steps,
                    double a, double b, double c, double eps)
{
    const size_t total = rows * cols;
    double norm2 = 0.0;
    for (size_t i = 0u; i < total; i++) norm2 += G[i] * G[i];
    if (!(norm2 > 1e-30)) return;

    const double eps_floor = 1e-7;
    const double inv_norm = 1.0 / (sqrt(norm2) + (eps > eps_floor ? eps : eps_floor));
    const double tol = (eps > 1e-6) ? eps : 1e-6;
    const int transposed = (rows > cols);
    const size_t m = transposed ? cols : rows;
    const size_t n = transposed ? rows : cols;
    const size_t mn = m * n;
    const size_t mm = m * m;

    double *X = (double *)calloc(mn, sizeof(double));
    double *Xn = (double *)calloc(mn, sizeof(double));
    double *A = (double *)calloc(mm, sizeof(double));
    double *A2 = (double *)calloc(mm, sizeof(double));
    double *B = (double *)calloc(mm, sizeof(double));
    if (!X || !Xn || !A || !A2 || !B) {
        free(X); free(Xn); free(A); free(A2); free(B);
        return;
    }

    if (transposed) {
        for (size_t r = 0u; r < rows; r++)
            for (size_t k = 0u; k < cols; k++)
                X[k * rows + r] = G[r * cols + k] * inv_norm;
    } else {
        for (size_t i = 0u; i < total; i++) X[i] = G[i] * inv_norm;
    }

    for (int it = 0; it < steps; it++) {
        for (size_t i = 0u; i < m; i++)
            for (size_t j = 0u; j < m; j++) {
                double s = 0.0;
                for (size_t k = 0u; k < n; k++) s += X[i * n + k] * X[j * n + k];
                A[i * m + j] = s;
            }
        double res2 = 0.0;
        for (size_t i = 0u; i < m; i++)
            for (size_t j = 0u; j < m; j++) {
                double d = A[i * m + j] - ((i == j) ? 1.0 : 0.0);
                res2 += d * d;
            }
        if (sqrt(res2 / (double)m) <= tol) break;
        for (size_t i = 0u; i < m; i++)
            for (size_t j = 0u; j < m; j++) {
                double s = 0.0;
                for (size_t k = 0u; k < m; k++) s += A[i * m + k] * A[k * m + j];
                A2[i * m + j] = s;
            }
        for (size_t i = 0u; i < mm; i++) B[i] = b * A[i] + c * A2[i];
        for (size_t i = 0u; i < m; i++)
            for (size_t j = 0u; j < n; j++) {
                double s = 0.0;
                for (size_t k = 0u; k < m; k++) s += B[i * m + k] * X[k * n + j];
                Xn[i * n + j] = a * X[i * n + j] + s;
            }
        double *tmp = X;
        X = Xn;
        Xn = tmp;
    }

    if (transposed) {
        for (size_t r = 0u; r < rows; r++)
            for (size_t k = 0u; k < cols; k++)
                G[r * cols + k] = X[k * rows + r];
    } else {
        memcpy(G, X, total * sizeof(double));
    }
    free(X); free(Xn); free(A); free(A2); free(B);
}

/* Independent reference of one Muon matrix step: Nesterov momentum, NS5
 * orthogonalization, rectangular aspect scale and decoupled weight decay. */
static void muon_ref_matrix(double muon_lr, double muon_beta, int ns_steps,
                            double ns_a, double ns_b, double ns_c,
                            double lr, double weight_decay, double clip,
                            size_t rows, size_t cols,
                            const double *p_in, const double *g_in,
                            double *mom, double *p_out)
{
    const size_t n = rows * cols;
    double *scratch = (double *)malloc(n * sizeof(double));
    if (!scratch) return;
    for (size_t i = 0u; i < n; i++) {
        double g = g_in[i] * clip;
        double buf = muon_beta * mom[i] + g;
        mom[i] = buf;
        scratch[i] = g + muon_beta * buf;
    }
    ns5_ref(scratch, rows, cols, ns_steps, ns_a, ns_b, ns_c, 1e-7);
    const double shape = sqrt(fmax(1.0, (double)rows / (double)cols));
    const double scale = muon_lr * shape;
    for (size_t i = 0u; i < n; i++) {
        double p = p_in[i];
        if (weight_decay > 0.0) p *= (1.0 - lr * weight_decay);
        p -= scale * scratch[i];
        p_out[i] = p;
    }
    free(scratch);
}

/* Independent reference of one AdamW parameter step (the pre-change GPU
 * behavior the gate must reject). */
static double adamw_ref_param(double p, double m_prev, double v_prev,
                              double g_raw, double clip, int step, double lr,
                              const WuBuAdamWConfig *cfg, int use_wd)
{
    double inv_bc1 = 1.0 / (1.0 - pow(cfg->beta1, (double)step));
    double inv_bc2 = 1.0 / (1.0 - pow(cfg->beta2, (double)step));
    double g = g_raw * clip;
    double mv = cfg->beta1 * m_prev + (1.0 - cfg->beta1) * g;
    double vv = cfg->beta2 * v_prev + (1.0 - cfg->beta2) * g * g;
    double p_after = use_wd ? p * (1.0 - lr * cfg->weight_decay) : p;
    double update = lr * inv_bc1 * mv / (sqrt(vv * inv_bc2) + cfg->eps);
    return p_after - update;
}

static size_t build_tracked_mats(const WuBuModel *m, TrackedMat *mats)
{
    const size_t D = m->cfg.d_model;
    const size_t F = m->cfg.d_ff;
    const size_t base = m->off_layers;
    mats[0].name = "w_in";    mats[0].off = base + m->lo_w_in;    mats[0].rows = D; mats[0].cols = D;
    mats[1].name = "w_decay"; mats[1].off = base + m->lo_w_decay; mats[1].rows = D; mats[1].cols = D;
    mats[2].name = "w_out";   mats[2].off = base + m->lo_w_out;   mats[2].rows = D; mats[2].cols = D;
    mats[3].name = "w_gate";  mats[3].off = base + m->lo_w_gate;  mats[3].rows = F; mats[3].cols = D;
    mats[4].name = "w_up";    mats[4].off = base + m->lo_w_up;    mats[4].rows = F; mats[4].cols = D;
    mats[5].name = "w_down";  mats[5].off = base + m->lo_w_down;  mats[5].rows = D; mats[5].cols = F;
    return 6u;
}

static void test_gpu_muon_matches_production(void)
{
    WuBuConfig cfg = tiny_cfg(WUBU_OPT_MUON);
    cfg.muon_lr = 0.05f;
    cfg.muon_beta = 0.9f;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 9911ULL) == 0);
    if (g_failures) return;

    const WuBuAdamWConfig prod = wubu_adamw_config_default();
    const size_t T = 16u;
    const size_t n_tokens = 2u * T + 1u;
    uint8_t *tokens = make_tokens(n_tokens, 0x5EED5EED1234ABCDull);
    CHECK(tokens != NULL);
    if (!tokens) { wubu_free(&m); return; }

    const double lr = 0.02;
    const double grad_clip = 1.0;

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double *ref_mom = (double *)calloc(m.n_params, sizeof(double));
    double *p_in = (double *)calloc(m.n_params, sizeof(double));
    double *g_in = (double *)calloc(m.n_params, sizeof(double));
    double *p_muon_expect = (double *)calloc(m.n_params, sizeof(double));
    double *p_adamw_expect = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad && ref_mom && p_in && g_in && p_muon_expect && p_adamw_expect);
    if (!grad || !ref_mom || !p_in || !g_in || !p_muon_expect || !p_adamw_expect) {
        free(grad); free(ref_mom); free(p_in); free(g_in);
        free(p_muon_expect); free(p_adamw_expect);
        free(tokens); wubu_free(&m); return;
    }

    TrackedMat mats[6];
    const size_t n_mats = build_tracked_mats(&m, mats);

    double worst_err = 0.0;
    double worst_adamw_gap = 0.0;

    for (int step = 1; step <= 2; step++) {
        const uint8_t *window = tokens + (size_t)(step - 1) * T;
        memset(grad, 0, m.n_params * sizeof(double));
        double bn2 = 0.0;
        double loss = wubu_seq_forward_backward(&m, window, T, grad, &bn2);
        CHECK(isfinite(loss));

        double gn2 = 0.0;
        for (size_t i = 0u; i < m.n_params; i++) gn2 += grad[i] * grad[i];
        double gnorm = sqrt(gn2);
        double clip = (grad_clip > 0.0 && gnorm > grad_clip)
                    ? grad_clip / gnorm : 1.0;

        for (size_t k = 0u; k < n_mats; k++) {
            const size_t off = mats[k].off;
            const size_t n = mats[k].rows * mats[k].cols;
            for (size_t i = 0u; i < n; i++) {
                p_in[off + i] = (double)m.params[off + i];
                g_in[off + i] = grad[off + i];
            }
            muon_ref_matrix((double)cfg.muon_lr, (double)cfg.muon_beta,
                            (int)cfg.ns_steps, (double)cfg.ns_a,
                            (double)cfg.ns_b, (double)cfg.ns_c,
                            lr, prod.weight_decay, clip,
                            mats[k].rows, mats[k].cols,
                            p_in + off, g_in + off, ref_mom + off,
                            p_muon_expect + off);
            for (size_t i = 0u; i < n; i++) {
                p_adamw_expect[off + i] =
                    adamw_ref_param(p_in[off + i],
                                    m.opt_m ? (double)m.opt_m[off + i] : 0.0,
                                    m.opt_v ? (double)m.opt_v[off + i] : 0.0,
                                    g_in[off + i], clip, step, lr, &prod, 1);
            }
        }

        WuBuGpuModelStepResult res;
        memset(&res, 0, sizeof(res));
        int rc = wubu_gpu_model_train_step(&m, window, T + 1u, T, lr,
                                           grad_clip, &prod, &res);
        CHECK(rc == 0);
        CHECK(res.finite);

        for (size_t k = 0u; k < n_mats; k++) {
            const size_t off = mats[k].off;
            const size_t n = mats[k].rows * mats[k].cols;
            for (size_t i = 0u; i < n; i++) {
                double got = (double)m.params[off + i];
                double err = fabs(got - p_muon_expect[off + i]);
                double gap = fabs(got - p_adamw_expect[off + i]);
                if (err > worst_err) worst_err = err;
                if (gap > worst_adamw_gap) worst_adamw_gap = gap;
                if (err >= PARITY_TOL) {
                    fprintf(stderr,
                            "FAIL step=%d mat=%s idx=%zu got=%.9f muon=%.9f adamw=%.9f err=%.3e\n",
                            step, mats[k].name, i, got, p_muon_expect[off + i],
                            p_adamw_expect[off + i], err);
                    g_failures++;
                }
            }
        }
    }

    printf("[gpu-muon-parity] worst_err=%.3e adamw_gap=%.3e "
           "(gate: err<%.1e, gap>%.1e)\n",
           worst_err, worst_adamw_gap, PARITY_TOL, SEPARATION_TOL);
    CHECK(worst_err < PARITY_TOL);
    CHECK(worst_adamw_gap > SEPARATION_TOL);

    free(grad); free(ref_mom); free(p_in); free(g_in);
    free(p_muon_expect); free(p_adamw_expect);
    free(tokens);
    wubu_free(&m);
}

static void test_gpu_riem_muon_dispatch(void)
{
    WuBuConfig cfg = tiny_cfg(WUBU_OPT_RIEMANN_MUON);
    cfg.muon_lr = 0.05f;
    cfg.muon_beta = 0.9f;
    cfg.muon_curv = 0.05f;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 9911ULL) == 0);
    if (g_failures) return;

    const WuBuAdamWConfig prod = wubu_adamw_config_default();
    const size_t T = 16u;
    const size_t n_tokens = 2u * T + 1u;
    uint8_t *tokens = make_tokens(n_tokens, 0x5EED5EED1234ABCDull);
    CHECK(tokens != NULL);
    if (!tokens) { wubu_free(&m); return; }

    const double lr = 0.02;
    const double grad_clip = 1.0;
    const double muon_curv = (double)cfg.muon_curv;
    const double c_weight = (muon_curv > 0.0) ? muon_curv
                                              : (1.0 / (8.0 * (double)cfg.d_model));
    const double step_muon_lr = (double)cfg.muon_lr;

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double *ref_X = (double *)calloc(m.n_params, sizeof(double));
    double *ref_M = (double *)calloc(m.n_params, sizeof(double));
    double *p_adamw_expect = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad && ref_X && ref_M && p_adamw_expect);
    if (!grad || !ref_X || !ref_M || !p_adamw_expect) {
        free(grad); free(ref_X); free(ref_M); free(p_adamw_expect);
        free(tokens); wubu_free(&m); return;
    }

    TrackedMat mats[6];
    const size_t n_mats = build_tracked_mats(&m, mats);
    for (size_t k = 0u; k < n_mats; k++) {
        const size_t off = mats[k].off;
        const size_t n = mats[k].rows * mats[k].cols;
        for (size_t i = 0u; i < n; i++) ref_X[off + i] = (double)m.params[off + i];
    }

    double worst_err = 0.0;
    double worst_adamw_gap = 0.0;

    for (int step = 1; step <= 2; step++) {
        const uint8_t *window = tokens + (size_t)(step - 1) * T;
        memset(grad, 0, m.n_params * sizeof(double));
        double bn2 = 0.0;
        double loss = wubu_seq_forward_backward(&m, window, T, grad, &bn2);
        CHECK(isfinite(loss));

        double gn2 = 0.0;
        for (size_t i = 0u; i < m.n_params; i++) gn2 += grad[i] * grad[i];
        double gnorm = sqrt(gn2);
        double clip = (grad_clip > 0.0 && gnorm > grad_clip)
                    ? grad_clip / gnorm : 1.0;

        for (size_t k = 0u; k < n_mats; k++) {
            const size_t off = mats[k].off;
            const size_t n = mats[k].rows * mats[k].cols;
            for (size_t i = 0u; i < n; i++) {
                p_adamw_expect[off + i] =
                    adamw_ref_param((double)m.params[off + i],
                                    m.opt_m ? (double)m.opt_m[off + i] : 0.0,
                                    m.opt_v ? (double)m.opt_v[off + i] : 0.0,
                                    grad[off + i], clip, step, lr, &prod, 1);
            }
        }

        WuBuGpuModelStepResult res;
        memset(&res, 0, sizeof(res));
        int rc = wubu_gpu_model_train_step(&m, window, T + 1u, T, lr,
                                           grad_clip, &prod, &res);
        CHECK(rc == 0);
        CHECK(res.finite);

        /* Reference: run the production Riemannian-Muon step over each tracked
         * matrix with the same config the GPU step reads from m.cfg. */
        for (size_t k = 0u; k < n_mats; k++) {
            const size_t off = mats[k].off;
            const size_t n = mats[k].rows * mats[k].cols;
            double *Xbuf = (double *)calloc(n, sizeof(double));
            double *Gbuf = (double *)calloc(n, sizeof(double));
            double *Mbuf = (double *)calloc(n, sizeof(double));
            CHECK(Xbuf && Gbuf && Mbuf);
            if (!Xbuf || !Gbuf || !Mbuf) {
                free(Xbuf); free(Gbuf); free(Mbuf);
                break;
            }
            for (size_t i = 0u; i < n; i++) {
                Xbuf[i] = ref_X[off + i];
                Gbuf[i] = grad[off + i] * clip;
                Mbuf[i] = ref_M[off + i];
            }
            WuBuRiemMuon st;
            memset(&st, 0, sizeof(st));
            st.rows = mats[k].rows;
            st.cols = mats[k].cols;
            st.n = n;
            st.beta1 = (double)cfg.muon_beta;
            st.eps = 1e-8;
            st.max_tangent_norm = 1.0;
            st.ball_margin = 1e-6;
            st.spectral_scale = 1.0;
            st.ns.steps = (int)cfg.ns_steps;
            st.ns.a = (double)cfg.ns_a;
            st.ns.b = (double)cfg.ns_b;
            st.ns.c = (double)cfg.ns_c;
            st.ns.eps = 1e-7;
            st.mom = Mbuf;
            st.t = (uint64_t)step;
            int rrc = wubu_riem_muon_step(&st, c_weight, Xbuf, Gbuf, step_muon_lr);
            CHECK(rrc == 0);

            for (size_t i = 0u; i < n; i++) {
                double got = (double)m.params[off + i];
                double err = fabs(got - Xbuf[i]);
                double gap = fabs(got - p_adamw_expect[off + i]);
                if (err > worst_err) worst_err = err;
                if (gap > worst_adamw_gap) worst_adamw_gap = gap;
                ref_X[off + i] = (double)(float)Xbuf[i];
                ref_M[off + i] = (double)(float)Mbuf[i];
                if (err >= PARITY_TOL) {
                    fprintf(stderr,
                            "FAIL step=%d mat=%s idx=%zu got=%.9f riem=%.9f adamw=%.9f err=%.3e\n",
                            step, mats[k].name, i, got, Xbuf[i],
                            p_adamw_expect[off + i], err);
                    g_failures++;
                }
            }
            free(Xbuf); free(Gbuf); free(Mbuf);
        }
    }

    printf("[gpu-riem-muon-dispatch] worst_err=%.3e adamw_gap=%.3e "
           "(gate: err<%.1e, gap>%.1e)\n",
           worst_err, worst_adamw_gap, PARITY_TOL, SEPARATION_TOL);
    CHECK(worst_err < PARITY_TOL);
    CHECK(worst_adamw_gap > SEPARATION_TOL);

    free(grad); free(ref_X); free(ref_M); free(p_adamw_expect);
    free(tokens);
    wubu_free(&m);
}

int main(void)
{
    test_gpu_muon_matches_production();
    test_gpu_riem_muon_dispatch();

    if (g_failures != 0) {
        fprintf(stderr, "test_wubu_gpu_muon_parity: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_wubu_gpu_muon_parity: ALL PASS\n");
    return 0;
}

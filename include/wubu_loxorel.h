/*
 * wubu_loxorel.h -- passive epsilon-Loxo-Rel causal propagator (opt-in).
 *
 * Spin Transformer paper section 5.1, Definition 1, Eqs. (5.1)-(5.4).
 * A head of even width d_h = 2m is partitioned into m orthogonal 2-planes;
 * a key k_j is transported to query i by the retarded full-plane propagator
 *
 *   G_R,h(D) = Theta(D) exp([-Gamma_h/2 I + sum_r (eta_h,r/2 Pi_r - Omega_h,r Jhat_r)] D)
 *            = Theta(D) bigoplus_r exp(-(Gamma_h - eta_h,r) D / 2) R2(-Omega_h,r D)
 *
 * with causal lag D = tau_i - tau_j >= 0, isotropic decay Gamma_h >= 0,
 * per-plane rapidity |eta_h,r| <= Gamma_h, rotary frequency Omega_h,r and
 * mixed-state floor eps_rel > 0.  The regularized survival weight is
 *
 *   K_rel(D;k) = ( ||G_R(D) k||^2 + (eps_rel^2/m) sum_r exp(-(Gamma_h-eta_h,r) D) )
 *                / ( ||k||^2 + eps_rel^2 )
 *
 * and the transported key is k_{j->i} = G_R(D) k_j / sqrt(K_rel(D;k_j)).
 * The causal attention score is log K_rel + beta q_i^T k_{j->i} with the
 * baseband value v_j left unrotated.  Every paper number is an unreproduced
 * claim until the local same-seed gate agrees.
 *
 * Default off in WuBu: the baseline Geodesic RoPE transport is unchanged.
 */
#ifndef WUBU_LOXOREL_H
#define WUBU_LOXOREL_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t n_heads;
    uint32_t d_head;      /* even, d_head = 2m >= 2 */
    double   eps_rel;     /* mixed-state floor > 0 */
    const double *gamma;  /* [n_heads] Gamma_h >= 0 */
    const double *eta;    /* [n_heads * (d_head/2)] |eta_h,r| <= Gamma_h */
    const double *omega;  /* [n_heads * (d_head/2)] */
} WuBuLoxoRelCfg;

/* Fill per-head/plane rates from an isotropic Gamma and the RoPE plane
 * frequencies (Omega_h,r = omega_scale * rope_base^(-2r/d_head),
 * eta_h,r = eta_scale * Omega_h,r clamped to |eta| <= Gamma).  Arrays are
 * caller-owned with n_heads / (n_heads * d_head/2) doubles. */
int wubu_loxorel_params_from_rope(uint32_t n_heads, uint32_t d_head,
                                  double rope_base, double gamma,
                                  double eta_scale, double omega_scale,
                                  double *gamma_out, double *eta_out,
                                  double *omega_out);

/* Validate head/plane shape, eps floor and the passivity constraint
 * Gamma_h >= max_r |eta_h,r|.  Returns 0 ok, negative fail-closed. */
int wubu_loxorel_validate(const WuBuLoxoRelCfg *cfg);

/* Retarded propagator action out = G_R,h(lag) k.  lag < 0 returns the zero
 * vector (Theta(D) causal support).  Returns 0 ok, negative on bad input. */
int wubu_loxorel_propagate(const WuBuLoxoRelCfg *cfg, uint32_t head,
                           double lag, const double *k, double *out);

/* Regularized survival weight K_rel^(eps)(lag; k).  Retarded: returns 0 for
 * lag < 0 and for invalid input. */
double wubu_loxorel_survival(const WuBuLoxoRelCfg *cfg, uint32_t head,
                             double lag, const double *k);

/* Transported key k_{j->i} = G_R,h(D) k / sqrt(K_rel).  lag < 0 zeros. */
int wubu_loxorel_transport_key(const WuBuLoxoRelCfg *cfg, uint32_t head,
                               double lag, const double *k, double *out);

/* Causal attention for one head over T keys with lags tau_i - tau_j >= 0.
 * q,k,v are [T * d_head], taus is [T].  out is [T * d_head]. */
int wubu_loxorel_attention_forward(const WuBuLoxoRelCfg *cfg, uint32_t head,
                                   const double *q, const double *k,
                                   const double *v, const double *taus,
                                   size_t T, double beta, double *out);

/* Last query row only (position T-1) of the causal attention above.  Used by
 * the streaming path so per-token cost is O(T) instead of O(T^2). */
int wubu_loxorel_attention_last_row_forward(const WuBuLoxoRelCfg *cfg,
                                            uint32_t head,
                                            const double *q, const double *k,
                                            const double *v, const double *taus,
                                            size_t T, double beta, double *out);

/* Exact backward of wubu_loxorel_attention_forward.  Gradients accumulate
 * into dq/dk/dv (caller zeroes them). */
int wubu_loxorel_attention_backward(const WuBuLoxoRelCfg *cfg, uint32_t head,
                                    const double *q, const double *k,
                                    const double *v, const double *taus,
                                    size_t T, double beta, const double *dout,
                                    double *dq, double *dk, double *dv);

/* Sequence transport used as the opt-in attention position transport.
 * x and out are [T][n_heads][d_head] (token-major).  Each head uses
 * q = k = v = x_h with tau_i = pos_offset + i. */
int wubu_loxorel_sequence_forward(const WuBuLoxoRelCfg *cfg, double beta,
                                  const float *x, size_t T, size_t pos_offset,
                                  float *out);

/* Exact backward of wubu_loxorel_sequence_forward; accumulates dL/dx into
 * dx (caller zeroes dx).  Requires the raw (pre-transport) x. */
int wubu_loxorel_sequence_backward(const WuBuLoxoRelCfg *cfg, double beta,
                                   const float *x, size_t T, size_t pos_offset,
                                   const float *dy, float *dx);

/* Single-token step: hist is a chronological [count][n_heads][d_head] window
 * that already includes the current raw key at row count-1.  Writes the
 * transported current token (row count-1) into out [d_head * n_heads]. */
int wubu_loxorel_step_forward(const WuBuLoxoRelCfg *cfg, double beta,
                              const float *hist, size_t count,
                              size_t n_heads, size_t d_head, float *out);

#endif /* WUBU_LOXOREL_H */
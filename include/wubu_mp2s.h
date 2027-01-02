/*
 * wubu_mp2s.h -- Two-sided Kronecker MP-2S(p=1/2) optimizer.
 *
 * Reuses the Newton-Schulz owners in wubu_opt.c:
 *   - wubu_ns_inv_sqrt()  Higham coupled inverse square root for Chat^-1/2 / Lhat^-1/2
 *   - wubu_newton_schulz5() Muon minimax quintic polar5 for the update polar factor
 *
 * The optimizer is opt-in (opt_type == WUBU_OPT_MP2S).  It consumes raw per-matrix
 * activation covariance X^T X (Cin) and output-gradient covariance GY^T GY (Lout)
 * that the model forward/backward accumulates while training.
 */
#ifndef WUBU_MP2S_H
#define WUBU_MP2S_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    WUBU_MP2S_W_IN = 0,
    WUBU_MP2S_W_DECAY = 1,
    WUBU_MP2S_W_OUT = 2,
    WUBU_MP2S_W_GATE = 3,
    WUBU_MP2S_W_UP = 4,
    WUBU_MP2S_W_DOWN = 5,
    WUBU_MP2S_N_MATS = 6
} WuBuMp2sKind;

typedef struct {
    double beta_c;        /* EMA decay for Cin/Lout (0.92) */
    double lambda_c;      /* damping toward I (0.10) */
    double mu;            /* Nesterov momentum (0.95) */
    double c_rms;         /* Moonlight RMS scale (0.45) */
    double lambda_wd;     /* weight decay (0.01) */
    int    refresh_every; /* inverse-sqrt refresh period (4) */
    int    inv_iters;     /* 0 => auto 8..16 */
    double inv_tol;
    int    polar_steps;   /* five minimax quintic iterations */
    double plain_lr;      /* optional LR override (<=0 uses Muon LR) */
} WuBuMp2sCfg;

void wubu_mp2s_cfg_default(WuBuMp2sCfg *cfg);

typedef struct WuBuMp2sMat WuBuMp2sMat;
typedef struct WuBuMp2sState WuBuMp2sState;

WuBuMp2sState *wubu_mp2s_state_create(size_t n_layers, size_t d_model, size_t d_ff);
void wubu_mp2s_state_destroy(WuBuMp2sState *st);
size_t wubu_mp2s_state_bytes(const WuBuMp2sState *st);

/* Forward/backward raw second-moment accumulation (thread-safe). */
void wubu_mp2s_observe_cin(WuBuMp2sState *st, size_t layer, int kind,
                           const float *X, size_t n_tokens, size_t din);
void wubu_mp2s_observe_lout(WuBuMp2sState *st, size_t layer, int kind,
                            const float *GY, size_t n_tokens, size_t dout);

/* One MP-2S update on a stored (dout x din) row-major weight matrix. */
int wubu_mp2s_step(WuBuMp2sState *st, size_t layer, int kind,
                   float *W, const double *G, double clip_scale,
                   double lr, double weight_decay, uint64_t step,
                   const WuBuMp2sCfg *cfg);

int wubu_mp2s_precond_ready(const WuBuMp2sState *st, size_t layer, int kind);

/* Deterministic unit/FD gate (NS inverse sqrt + polar5/polar_ex + fail-closed). */
int wubu_mp2s_unit_gate(char *err, size_t err_cap);

size_t wubu_mp2s_state_blob_bytes(const WuBuMp2sState *st);
int wubu_mp2s_state_export(const WuBuMp2sState *st, uint8_t *buf, size_t cap, size_t *written);
int wubu_mp2s_state_import(WuBuMp2sState *st, const uint8_t *buf, size_t len);

#endif /* WUBU_MP2S_H */

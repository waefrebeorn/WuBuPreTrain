#ifndef WUBU_HUGINN_H
#define WUBU_HUGINN_H

#include <stddef.h>
#include <stdint.h>

/*
 * Huginn-style fixed-point loop-training protocol (opt-in, default off).
 *
 * Source: Spin Transformer paper section 7.3 Eq. (7.7) and surrounding
 * protocol (conceptual LLM-generated draft; every paper number is an
 * unreproduced claim until a same-seed gate agrees).
 *
 * The four parts are exposed as small, testable primitives:
 *   (i)   time-homogeneous per-cycle scalars gamma_m, lambda_anc, gamma_a,
 *   (ii)  stationary isometric cycle bridge Q_cyc in SO(d_head) per head,
 *   (iii) post-prelude Zeeman anchor (live anchor gradients only),
 *   (iv)  stochastic detached pre-loops with fixed-depth BPTT (plan below).
 *
 * The model integration consumes the plan and the injection/bridge helpers.
 */

typedef struct {
    uint32_t layer;      /* physical layer index                        */
    uint32_t cycle;      /* global core cycle index r >= 0              */
    uint8_t  inject;     /* 1 = anchored injection at this core slot    */
    uint8_t  detached;   /* 1 = forward-only pre-loop (stop-gradient)   */
    uint8_t  is_core;
    uint8_t  is_coda;
    uint8_t  is_prelude;
    uint8_t  is_loop_end;
} WuBuHuginnSlot;

/*
 * Build the prelude / detached pre-loop / BPTT / coda slot plan for a
 * WuBuPreTrain loop schedule where layer 0 is the prelude, layers
 * 1..n_layers-2 are the shared core, and layer n_layers-1 is the coda.
 * r_pre pre-loop cycles are marked detached; r_bptt fixed cycles stay live.
 * `prelude_out` is the x-chain node that holds the post-prelude spinor.
 * Returns 0 on success, negative on bad shape (fails closed).
 */
int wubu_huginn_plan(uint32_t n_layers, uint32_t r_pre, uint32_t r_bptt,
                     WuBuHuginnSlot *slots, size_t max_slots,
                     size_t *n_slots, size_t *n_active, size_t *prelude_out);

/* Deterministic uniform draw in [0, pre_max]. */
uint32_t wubu_huginn_sample_pre(uint64_t seed, uint32_t pre_max);

/* Per-head stationary bridge angle from the shared bridge angle. */
double wubu_huginn_bridge_angle_head(double angle, uint32_t head, uint32_t n_heads);

/*
 * Build the full per-head SO(d_head) bridge matrix (row-major [H][dh][dh]).
 * The bridge is a block-diagonal Givens rotation in SO(dh) with determinant 1.
 * Returns 0 on success, negative on bad shape.
 */
int wubu_huginn_bridge_matrix(uint32_t n_heads, uint32_t d_head, double angle,
                              double *q_out);

/*
 * Apply the stationary cycle bridge to [T, H*d_head] then mix with the anchor:
 *   z = gamma_m * Q(xl) + lambda_anc * gamma_a * anchor
 * The rotation is the identity when bridge_angle == 0.0.
 * Returns 0 on success, negative on bad shape.
 */
int wubu_huginn_inject_fwd(double gamma_m, double lambda_anc, double gamma_a,
                           double bridge_angle,
                           const float *xl, const float *anchor,
                           size_t T, uint32_t n_heads, uint32_t d_head,
                           float *z_out);

/*
 * Backward of wubu_huginn_inject_fwd.  `dxl` is overwritten (gradient w.r.t.
 * the main state before the bridge); `danchor` is accumulated (live anchor
 * gradient routed through the prelude and front-end).
 */
int wubu_huginn_inject_bwd(double gamma_m, double lambda_anc, double gamma_a,
                           double bridge_angle,
                           const float *dz,
                           size_t T, uint32_t n_heads, uint32_t d_head,
                           float *dxl_out, float *danchor_acc);

#endif /* WUBU_HUGINN_H */